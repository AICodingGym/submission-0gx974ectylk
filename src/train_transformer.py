"""
阶段 3：Transformer 单模训练（昇腾 910B NPU）
=================================================
对应 report/report.md 八、完整解决路线 / 阶段 3。

目标：
  - 在昇腾 910B NPU 上训练 DeBERTa-v3 单模，拿到 5 折 OOF 与 test 预测。
  - 输出供阶段 4 集成 stacking 使用的 6 类概率元特征。

硬件适配：
  - 本机无 NVIDIA GPU，使用 8×Ascend 910B4（每卡 32GB）。
  - 通过 torch_npu 把张量放到 npu 设备；AMP 使用 torch.amp(npu)。
  - 单进程训练单折（--fold K），多卡并行由 run_transformer_all_folds.sh 启动。
  - 也可 --fold all 在单卡上顺序跑完 5 折。

设计要点（对应 report 阶段 3）：
  1. 骨干：默认 microsoft/deberta-v3-base，可切换 large / small / roberta-large。
  2. 任务头：
       --head cls  : 6 类分类头 + CrossEntropy(weight=class_weight)（默认，推荐）
       --head reg  : 回归头 + MSE，推理 round 到 [1,6]
  3. 输入：max_length=1024（deberta-v3-large 可覆盖 ~70% 全文），长文取头部截断。
  4. 训练：AdamW + cosine LR，lr=2e-5，epochs=3，batch=8，grad_accum=2（等效 16）。
  5. 正则：AWP（对抗权重扰动，--awp）、dropout、label smoothing（--label_smoothing）。
  6. Prompt-aware：--use_prompt 把 prompt_id 嵌入拼到 pooled 输出后。
  7. 后处理：每折 OOF 做阈值优化；多折概率平均后再做一次全局阈值优化。

输出（outputs/transformer/<alias>/）：
  - foldK/oof_proba_foldK.csv   该折 OOF 6 类概率
  - foldK/test_proba_foldK.csv  该折 test 6 类概率
  - oof_transformer.csv         5 折聚合 OOF（essay_id, score, pred, pred_thr）
  - test_pred_transformer.csv   test 聚合预测（essay_id, score）
  - submission.csv              提交格式

运行示例（单折）：
  source /usr/local/Ascend/ascend-toolkit/cann-8.5.2/set_env.sh
  export HF_ENDPOINT=https://hf-mirror.com
  python src/train_transformer.py --fold 0 --device 0 --model microsoft/deberta-v3-base

运行示例（单卡顺序跑 5 折）：
  python src/train_transformer.py --fold all --device 0

多卡并行跑 5 折：
  bash src/run_transformer_all_folds.sh
"""

import os
import sys
import time
import math
import shutil
import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import cohen_kappa_score

# ---- NPU：必须先 import torch_npu 注册 npu 后端 ----
import torch
import torch_npu  # noqa: F401  注册 Ascend 后端
from torch.utils.data import Dataset, DataLoader

from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoConfig,
    get_cosine_schedule_with_warmup,
)

# 项目内工具
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import (
    SCORE_MIN, SCORE_MAX, CLASSES, N_CLASSES,
    seed_everything, compute_qwk, optimize_thresholds,
    proba_to_labels_by_thr, add_prompt_feature, model_alias,
)

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# 路径
# ----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
TEST_PATH = os.path.join(DATA_DIR, "test.csv")

N_FOLDS = 5
SEED = 42


# ============================================================================
# 数据
# ============================================================================
class EssayDataset(Dataset):
    """作文数据集。

    长文策略：取头部 max_len 个 token（report 阶段 3：头部截断）。
    可选返回 prompt_id（用于 prompt-aware 模型）。
    """

    def __init__(self, texts, labels=None, tokenizer=None, max_len=1024,
                 prompt_ids=None):
        self.texts = list(texts)
        self.labels = labels  # None 表示无标签（test）
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.prompt_ids = prompt_ids  # None 表示不使用 prompt 特征

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        item = {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
        }
        # token_type_ids 仅部分模型有（如 BERT），DeBERTa-v3 不使用
        if "token_type_ids" in enc:
            item["token_type_ids"] = enc["token_type_ids"].squeeze(0)

        if self.labels is not None:
            item["label"] = torch.tensor(int(self.labels[idx]) - SCORE_MIN,
                                          dtype=torch.long)  # 0..5
        if self.prompt_ids is not None:
            # -1(未知) -> 映射到单独类别 7
            pid = self.prompt_ids[idx]
            item["prompt_id"] = torch.tensor(pid if pid >= 0 else 7,
                                              dtype=torch.long)
        return item


# ============================================================================
# 模型
# ============================================================================
class EssayModel(torch.nn.Module):
    """Transformer 骨干 + 任务头。

    - head='cls': pooled([CLS]) -> Linear -> 6 类 logits
    - head='reg': pooled([CLS]) -> Linear -> 1 维回归值
    - use_prompt: 把 prompt_id 嵌入拼到 pooled 特征后（prompt-aware）
    """

    def __init__(self, model_name, n_classes=N_CLASSES, head="cls",
                 use_prompt=False, n_prompts=8, prompt_emb_dim=16,
                 dropout=0.1, pooled="mean"):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.backbone = AutoModel.from_pretrained(model_name)
        hidden = self.config.hidden_size
        self.head_type = head
        self.use_prompt = use_prompt
        self.pooled = pooled

        feat_dim = hidden
        if use_prompt:
            self.prompt_emb = torch.nn.Embedding(n_prompts, prompt_emb_dim)
            feat_dim = hidden + prompt_emb_dim

        self.dropout = torch.nn.Dropout(dropout)
        if head == "cls":
            self.classifier = torch.nn.Linear(feat_dim, n_classes)
        elif head == "reg":
            self.regressor = torch.nn.Sequential(
                torch.nn.Linear(feat_dim, 256),
                torch.nn.LayerNorm(256),
                torch.nn.ReLU(),
                torch.nn.Dropout(dropout),
                torch.nn.Linear(256, 1),
            )
        else:
            raise ValueError(f"unknown head: {head}")

    def _pool(self, last_hidden_state, attention_mask):
        """池化：mean (按 mask) 或 cls。"""
        if self.pooled == "cls":
            return last_hidden_state[:, 0]
        # mean pooling with mask
        mask = attention_mask.unsqueeze(-1).float()
        summed = (last_hidden_state * mask).sum(1)
        cnt = mask.sum(1).clamp(min=1.0)
        return summed / cnt

    def forward(self, input_ids, attention_mask, token_type_ids=None,
                prompt_id=None):
        kwargs = dict(input_ids=input_ids, attention_mask=attention_mask)
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        out = self.backbone(**kwargs)
        feat = self._pool(out.last_hidden_state, attention_mask)
        if self.use_prompt and prompt_id is not None:
            feat = torch.cat([feat, self.prompt_emb(prompt_id)], dim=-1)
        feat = self.dropout(feat)
        if self.head_type == "cls":
            return self.classifier(feat)          # (B, 6)
        else:
            return self.regressor(feat).squeeze(-1)  # (B,)


# ============================================================================
# AWP（对抗权重扰动，可选）
# ============================================================================
class AWP:
    """Adversarial Weight Perturbation（report 阶段 3 可选提分手段）。

    参考：https://arxiv.org/abs/2004.05884
    在每步反向传播得到 grad 后，给参数加一个 adv_sigma*grad 的扰动，
    前向算一遍 adv loss 再反传，最后恢复参数。提升泛化。
    """

    def __init__(self, model, adv_param="weight", adv_lr=1.0, adv_eps=1e-4):
        self.model = model
        self.adv_param = adv_param
        self.adv_lr = adv_lr
        self.adv_eps = adv_eps
        self.backup = {}

    def _attack(self):
        for name, p in self.model.named_parameters():
            if p.requires_grad and self.adv_param in name:
                self.backup[name] = p.data.clone()
                norm = p.grad.norm(2, dim=list(range(1, p.grad.dim())), keepdim=True)
                norm = norm.clamp(min=self.adv_eps)
                adv = self.adv_lr * p.grad / (norm + 1e-8)
                p.data.add_(adv)

    def _restore(self):
        for name, p in self.model.named_parameters():
            if name in self.backup:
                p.data = self.backup[name]
        self.backup = {}

    def __call__(self, loss_fn):
        """返回一个上下文：进入时扰动参数，退出时恢复。

        用法：
            awp.attack_step()  # 扰动
            adv_loss = compute_loss(...)
            adv_loss.backward()
            awp.restore()      # 恢复
        """
        raise NotImplementedError  # 用下面两个方法

    def attack_step(self):
        self._attack()

    def restore(self):
        self._restore()


# ============================================================================
# 训练 / 评估
# ============================================================================
def get_class_weights(y_train_int):
    """按 1/freq 计算类别权重（处理类别不均衡）。"""
    counts = np.bincount(y_train_int, minlength=N_CLASSES).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = len(y_train_int) / (N_CLASSES * counts)
    return torch.tensor(weights, dtype=torch.float32)


def train_one_fold(args, fold, train_idx, val_idx, train_df, test_df,
                   tokenizer, device):
    """训练单折，返回该折 OOF 概率与 test 概率。"""
    print(f"\n{'='*70}\n[Fold {fold}] 训练开始  (device={device})\n{'='*70}")
    t_fold = time.time()

    # ---- 数据 ----
    tr_texts = train_df["full_text"].iloc[train_idx].values
    va_texts = train_df["full_text"].iloc[val_idx].values
    tr_labels = train_df["score"].iloc[train_idx].values
    va_labels = train_df["score"].iloc[val_idx].values
    te_texts = test_df["full_text"].values

    prompt_tr = train_df["prompt_id"].iloc[train_idx].values if args.use_prompt else None
    prompt_va = train_df["prompt_id"].iloc[val_idx].values if args.use_prompt else None
    prompt_te = test_df["prompt_id"].values if args.use_prompt else None

    tr_ds = EssayDataset(tr_texts, tr_labels, tokenizer, args.max_len, prompt_tr)
    va_ds = EssayDataset(va_texts, va_labels, tokenizer, args.max_len, prompt_va)
    te_ds = EssayDataset(te_texts, None, tokenizer, args.max_len, prompt_te)

    tr_dl = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True,
                       num_workers=args.num_workers, pin_memory=True, drop_last=True)
    va_dl = DataLoader(va_ds, batch_size=args.batch_size * 2, shuffle=False,
                       num_workers=args.num_workers, pin_memory=True)
    te_dl = DataLoader(te_ds, batch_size=args.batch_size * 2, shuffle=False,
                       num_workers=args.num_workers, pin_memory=True)

    # ---- 模型 ----
    model = EssayModel(
        args.model, n_classes=N_CLASSES, head=args.head,
        use_prompt=args.use_prompt, dropout=args.dropout, pooled=args.pooled,
    ).to(device)

    # ---- 优化器 / 调度器 / 损失 ----
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    grouped = [
        {"params": [p for n, p in model.named_parameters()
                    if not any(nd in n for nd in no_decay)],
         "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters()
                    if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(grouped, lr=args.lr, eps=1e-6)

    total_steps = math.ceil(len(tr_dl) / args.grad_accum) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # AMP（NPU）
    use_amp = args.amp
    scaler = torch.amp.GradScaler("npu", enabled=use_amp)

    # 损失（类别权重基于当前训练折的分布，更贴合 CV）
    if args.head == "cls":
        class_w = get_class_weights(tr_labels - SCORE_MIN).to(device)
        criterion = torch.nn.CrossEntropyLoss(
            weight=class_w, label_smoothing=args.label_smoothing
        )
    else:  # reg
        criterion = torch.nn.MSELoss()

    awp = AWP(model, adv_lr=args.awp_adv_lr, adv_eps=args.awp_eps) if args.awp else None

    best_qwk = -1.0
    best_state = None
    best_oof_proba = None

    for epoch in range(args.epochs):
        model.train()
        t_ep = time.time()
        running_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(tr_dl):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("npu", enabled=use_amp, dtype=torch.float16):
                if args.head == "cls":
                    logits = model(batch["input_ids"], batch["attention_mask"],
                                   batch.get("token_type_ids"), batch.get("prompt_id"))
                    loss = criterion(logits, batch["label"])
                else:
                    pred = model(batch["input_ids"], batch["attention_mask"],
                                 batch.get("token_type_ids"), batch.get("prompt_id"))
                    # 回归目标归一化到 [0,1]，预测时 *5 还原
                    target = (batch["label"].float() / (N_CLASSES - 1))
                    loss = criterion(pred, target)
                loss = loss / args.grad_accum

            scaler.scale(loss).backward()

            # AWP：在主 backward 之后、step 之前做对抗扰动。
            # 标准 AWP 流程：用当前 grad 扰动参数 -> 前向算 adv_loss -> backward（累加到 grad）
            # -> 恢复参数 -> 后续 step 用 (主+对抗) 梯度更新。注意不要在此处 zero_grad。
            if awp is not None and (step + 1) % args.grad_accum == 0:
                awp.attack_step()
                with torch.amp.autocast("npu", enabled=use_amp, dtype=torch.float16):
                    if args.head == "cls":
                        adv_logits = model(batch["input_ids"], batch["attention_mask"],
                                           batch.get("token_type_ids"), batch.get("prompt_id"))
                        adv_loss = criterion(adv_logits, batch["label"])
                    else:
                        adv_pred = model(batch["input_ids"], batch["attention_mask"],
                                         batch.get("token_type_ids"), batch.get("prompt_id"))
                        adv_loss = criterion(adv_pred, target)
                scaler.scale(adv_loss).backward()
                awp.restore()

            if (step + 1) % args.grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            running_loss += loss.item() * args.grad_accum
            if (step + 1) % args.log_every == 0:
                print(f"  [Fold {fold} Ep{epoch}] step {step+1}/{len(tr_dl)} "
                      f"loss={running_loss/(step+1):.4f} "
                      f"lr={scheduler.get_last_lr()[0]:.2e}")

        # ---- 验证 ----
        va_proba = evaluate(model, va_dl, device, args)
        # 两种头都返回 (n,6) 概率，统一用 argmax 取整数 score
        va_pred = va_proba.argmax(axis=1) + SCORE_MIN
        qwk = compute_qwk(va_labels, va_pred)
        ep_time = time.time() - t_ep
        print(f"[Fold {fold} Ep{epoch}] val QWK={qwk:.5f}  ({ep_time:.1f}s)")

        if qwk > best_qwk:
            best_qwk = qwk
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_oof_proba = va_proba.copy()

    # ---- 用最优权重预测 test ----
    if best_state is not None:
        model.load_state_dict(best_state)
    te_proba = evaluate(model, te_dl, device, args)  # (n_test, 6)

    print(f"[Fold {fold}] best val QWK={best_qwk:.5f}  "
          f"总用时 {time.time()-t_fold:.1f}s")

    # 释放
    del model, optimizer, scheduler, scaler
    torch.npu.empty_cache() if hasattr(torch.npu, "empty_cache") else None

    return best_oof_proba, te_proba, best_qwk, va_labels


def evaluate(model, dl, device, args):
    """推理，返回概率/回归值数组。

    - cls 头: 返回 (n, 6) softmax 概率
    - reg 头: 返回 (n, 6) 高斯软概率（由回归值转换，便于与 cls 头统一聚合/stacking）
    """
    model.eval()
    preds = []
    with torch.no_grad():
        for batch in dl:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("npu", enabled=args.amp, dtype=torch.float16):
                out = model(batch["input_ids"], batch["attention_mask"],
                            batch.get("token_type_ids"), batch.get("prompt_id"))
            if args.head == "cls":
                probs = torch.softmax(out, dim=1)
            else:
                # reg: sigmoid 得到 [0,1] 连续值 -> 映射到 [1,6] -> 高斯软概率
                v = torch.sigmoid(out).squeeze(-1)  # (B,) in [0,1]
                score = v * (N_CLASSES - 1)  # [0,5]
                k = torch.arange(1, N_CLASSES + 1, device=v.device, dtype=v.dtype)  # [1..6]
                # p_k ∝ exp(-(k - (score+1))^2 / (2 sigma^2))
                sigma = args.reg_sigma
                logits = -((k.unsqueeze(0) - (score.unsqueeze(1) + 1.0)) ** 2) / (2 * sigma ** 2)
                probs = torch.softmax(logits, dim=1)
            preds.append(probs.float().cpu().numpy())
    return np.concatenate(preds, axis=0)  # (n, 6) 两种头统一


# ============================================================================
# 主流程
# ============================================================================
def main():
    p = argparse.ArgumentParser(description="阶段3: Transformer 单模训练 (Ascend NPU)")
    p.add_argument("--model", default="microsoft/deberta-v3-base",
                   help="HF 骨干模型名")
    p.add_argument("--fold", default="0",
                   help="训练哪一折: 0..4 或 all(单卡顺序跑5折)")
    p.add_argument("--device", type=int, default=0, help="NPU 设备编号 0..7")
    p.add_argument("--max_len", type=int, default=1024)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--label_smoothing", type=float, default=0.0)
    p.add_argument("--head", choices=["cls", "reg"], default="cls")
    p.add_argument("--reg_sigma", type=float, default=0.6,
                   help="reg 头连续值转 6 类高斯软概率的 sigma")
    p.add_argument("--pooled", choices=["mean", "cls"], default="mean")
    p.add_argument("--use_prompt", action="store_true", help="启用 prompt-aware")
    p.add_argument("--amp", action="store_true", default=True, help="NPU AMP")
    p.add_argument("--no_amp", dest="amp", action="store_false")
    p.add_argument("--awp", action="store_true", help="启用 AWP 对抗训练")
    p.add_argument("--awp_adv_lr", type=float, default=1.0)
    p.add_argument("--awp_eps", type=float, default=1e-4)
    p.add_argument("--folds", type=int, default=N_FOLDS)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--log_every", type=int, default=50)
    args = p.parse_args()

    seed_everything(args.seed)

    # ---- 设备 ----
    device = f"npu:{args.device}"
    torch.npu.set_device(args.device)
    # 关闭 jit compile 以避免 NPU 上潜在问题
    try:
        torch.npu.set_compile_mode(jit_compile=False)
    except Exception:
        pass
    print(f"[环境] device={device}, model={args.model}, max_len={args.max_len}, "
          f"head={args.head}, use_prompt={args.use_prompt}, awp={args.awp}")
    print(f"[环境] torch={torch.__version__}, torch_npu={torch_npu.__version__}")

    # ---- 数据 ----
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    print(f"[数据] train={len(train_df)}, test={len(test_df)}")
    # prompt 识别（无论是否 use_prompt 都先算好，便于分层/分析）
    train_df = add_prompt_feature(train_df)
    test_df = add_prompt_feature(test_df)
    print(f"[数据] train prompt 分布: {dict(pd.Series(train_df['prompt_id']).value_counts().sort_index())}")

    # ---- tokenizer ----
    print(f"[模型] 加载 tokenizer: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    # ---- 折划分（按 score 分层，固定种子）----
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    splits = list(skf.split(train_df, train_df["score"]))

    # ---- 输出目录 ----
    alias = model_alias(args.model)
    out_root = os.path.join(OUT_DIR, "transformer", alias)
    os.makedirs(out_root, exist_ok=True)

    # ---- 决定要跑哪些折 ----
    if args.fold.lower() == "all":
        fold_ids = list(range(args.folds))
    else:
        fold_ids = [int(args.fold)]

    # 聚合容器（仅当跑 all 或多折时填）
    oof_proba_all = np.zeros((len(train_df), N_CLASSES), dtype=np.float64)
    oof_label_all = np.zeros(len(train_df), dtype=int)
    test_proba_all = np.zeros((len(test_df), N_CLASSES), dtype=np.float64)
    fold_qwk = {}

    for fid in fold_ids:
        train_idx, val_idx = splits[fid]
        seed_everything(args.seed + fid)
        oof_p, te_p, qwk, va_labels = train_one_fold(
            args, fid, train_idx, val_idx, train_df, test_df, tokenizer, device
        )

        fold_qwk[fid] = qwk
        oof_proba_all[val_idx] = oof_p
        oof_label_all[val_idx] = va_labels
        test_proba_all += te_p / len(fold_ids)

        # 保存单折结果
        fold_dir = os.path.join(out_root, f"fold{fid}")
        os.makedirs(fold_dir, exist_ok=True)
        pd.DataFrame(oof_p, columns=[f"proba_{c}" for c in CLASSES]).assign(
            essay_id=train_df["essay_id"].iloc[val_idx].values,
            score=va_labels,
        ).to_csv(os.path.join(fold_dir, "oof_proba_fold.csv"), index=False)
        pd.DataFrame(te_p, columns=[f"proba_{c}" for c in CLASSES]).assign(
            essay_id=test_df["essay_id"].values,
        ).to_csv(os.path.join(fold_dir, "test_proba_fold.csv"), index=False)

    # ---- 仅在跑全部折时做聚合与后处理 ----
    if len(fold_ids) == args.folds:
        # OOF argmax
        oof_pred = oof_proba_all.argmax(axis=1) + SCORE_MIN
        oof_qwk = compute_qwk(oof_label_all, oof_pred)
        print(f"\n[聚合] OOF QWK(argmax) = {oof_qwk:.5f}")

        # 阈值优化
        thr, oof_qwk_thr = optimize_thresholds(oof_proba_all, oof_label_all)
        print(f"[聚合] OOF QWK(thr优化) = {oof_qwk_thr:.5f}  thresholds={np.round(thr,3)}")

        # test 预测
        test_pred_argmax = test_proba_all.argmax(axis=1) + SCORE_MIN
        # test 连续分 -> 阈值切分
        from utils import _score_from_proba
        te_scores = _score_from_proba(test_proba_all)
        test_pred_thr = proba_to_labels_by_thr(te_scores, thr)

        # 保存
        # 1) OOF 聚合（含概率，供 stacking）
        oof_df = pd.DataFrame(oof_proba_all,
                              columns=[f"proba_{c}" for c in CLASSES])
        oof_df.insert(0, "essay_id", train_df["essay_id"].values)
        oof_df["score"] = oof_label_all
        oof_df["pred"] = oof_pred
        oof_df["pred_thr"] = oof_pred  # 这里直接用概率 argmax 对应的整数（阈值优化的连续分版本见下）
        oof_path = os.path.join(out_root, "oof_transformer.csv")
        oof_df.to_csv(oof_path, index=False)
        print(f"[输出] {oof_path}")

        # 2) test 聚合概率（供 stacking）
        te_df = pd.DataFrame(test_proba_all,
                             columns=[f"proba_{c}" for c in CLASSES])
        te_df.insert(0, "essay_id", test_df["essay_id"].values)
        te_path = os.path.join(out_root, "test_pred_transformer_proba.csv")
        te_df.to_csv(te_path, index=False)
        print(f"[输出] {te_path}")

        # 3) test 预测（阈值优化版作为最终提交）
        sub_df = pd.DataFrame({
            "essay_id": test_df["essay_id"].values,
            "score": test_pred_thr,
        })
        sub_path = os.path.join(out_root, "submission.csv")
        sub_df.to_csv(sub_path, index=False)
        print(f"[输出] {sub_path}")

        # 4) 额外保存 argmax 版 test 预测（对照）
        sub_argmax_path = os.path.join(out_root, "test_pred_transformer_argmax.csv")
        pd.DataFrame({"essay_id": test_df["essay_id"].values,
                      "score": test_pred_argmax}).to_csv(sub_argmax_path, index=False)

        # 5) 汇总
        print("\n" + "=" * 70)
        print(f"阶段 3 Transformer 单模结果汇总 ({args.model})")
        print("=" * 70)
        for fid in fold_ids:
            print(f"  Fold {fid}: QWK = {fold_qwk[fid]:.5f}")
        print(f"  OOF QWK (argmax)   = {oof_qwk:.5f}")
        print(f"  OOF QWK (阈值优化) = {oof_qwk_thr:.5f}")
        print(f"  Mean Fold QWK      = {np.mean(list(fold_qwk.values())):.5f}")
        print(f"  test 预测分布(阈值优化):")
        print(pd.Series(test_pred_thr).value_counts().sort_index().to_string())
        print("=" * 70)
    else:
        print(f"\n[完成] 已训练 fold {fold_ids}，未跑全部 {args.folds} 折，"
              f"跳过聚合。请运行剩余折后手动聚合，或使用 --fold all。")


if __name__ == "__main__":
    main()
