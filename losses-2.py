import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------
# 1. 交叉熵（原版）
# ----------------------------------------------------------------------------
def build_criterion(config):
    if config.get('mask_empty_in_loss', False):
        return nn.CrossEntropyLoss(ignore_index=0)
    return nn.CrossEntropyLoss()

# ----------------------------------------------------------------------------
# 2. 单模态改进版：CE + L1
# ----------------------------------------------------------------------------
def expect_distance_loss(outputs, Target, lam, scale=50.0, ignore_empty=True):
    n_cls = outputs.size(-1)
    idx = torch.arange(n_cls, device=outputs.device, dtype=outputs.dtype)

    logp = torch.log_softmax(outputs, dim=-1)
    tgt = Target.long().unsqueeze(-1)
    tgt_safe = tgt.clamp(0, n_cls - 1)
    valid = tgt.squeeze(-1) != 0

    ce_pos = -logp.gather(-1, tgt_safe).squeeze(-1)
    w_ce = valid.to(ce_pos.dtype) if ignore_empty else torch.ones_like(ce_pos)
    ce = (ce_pos * w_ce).sum() / w_ce.sum().clamp(min=1.0)

    expect = torch.zeros(Target.shape, device=outputs.device, dtype=outputs.dtype)
    for s in range(0, n_cls, 256):
        e = min(s + 256, n_cls)
        expect += (logp[..., s:e].exp() * idx[s:e]).sum(-1)

    l1 = (expect - Target.float()).abs()
    w_l1 = valid.to(l1.dtype)
    l1_px = (l1 * w_l1).sum() / w_l1.sum().clamp(min=1.0)

    loss = ce + lam * (l1_px / scale)
    return loss, ce.detach(), l1_px.detach()

def loss_type(config):
    t = config.get('loss_type')
    if t:
        return str(t).strip().lower()
    if float(config.get('expect_l1_lambda', 0) or 0) > 0:
        return 'ce_l1'
    return 'ce'

def compute_loss(outputs, Target, config, criterion):
    o, t = (outputs[:, 1:-1], Target[:, 1:-1]) if outputs.size(1) > 2 else (outputs, Target)
    if loss_type(config) == 'ce_l1':
        return expect_distance_loss(o, t,
                                    float(config.get('expect_l1_lambda', 0.3)),
                                    float(config.get('expect_l1_scale', 50.0)),
                                    ignore_empty=bool(config.get('mask_empty_in_loss', False)))
    loss = criterion(o.reshape(-1, o.size(-1)), t.reshape(-1).long())
    return loss, None, None

def multimodal_loss_ce_l1(traj_pred, conf_logits, Target, config, criterion):
    B, SL, N, K, _, _ = traj_pred.size()

    lam = float(config.get('expect_l1_lambda', 0.1))
    scale = float(config.get('expect_l1_scale', 50.0))

    o = traj_pred[:, 1:-1]                          # 剔除 sos/eos
    t = Target[:, 1:-1, :, config['xy_indx']]       # [B, S, N, 2]

    # ===== 关键：valid_agent 提前定义，后面任何地方用都不会报未赋值 =====
    valid_agent = (t.abs().sum(dim=(1, 3)) > 0)     # [B, N]

    n_cls = o.size(-1)
    idx = torch.arange(n_cls, device=o.device, dtype=o.dtype)

    loss_k_list = []
    l1_k_list = []

    for k in range(K):
        o_k = o[:, :, :, k]

        logp = torch.log_softmax(o_k, dim=-1)
        tgt = t.long().unsqueeze(-1)
        tgt_safe = tgt.clamp(0, n_cls - 1)
        valid = tgt.squeeze(-1) != 0                # 逐坐标 mask（先保持原样）

        # CE
        ce_pos = -logp.gather(-1, tgt_safe).squeeze(-1)
        w_ce = valid.to(ce_pos.dtype)
        ce_k = (ce_pos * w_ce).sum(dim=(1, 3)) / w_ce.sum(dim=(1, 3)).clamp(min=1.0)

        # 期望 L1
        expect = torch.zeros(t.shape, device=o.device, dtype=o.dtype)
        for s in range(0, n_cls, 256):
            e = min(s + 256, n_cls)
            expect += (logp[..., s:e].exp() * idx[s:e]).sum(-1)

        l1 = (expect - t.float()).abs()
        l1 = torch.clamp(l1, max=100.0)
        w_l1 = valid.to(l1.dtype)
        l1_k = (l1 * w_l1).sum(dim=(1, 3)) / w_l1.sum(dim=(1, 3)).clamp(min=1.0)

        loss_k = ce_k + lam * (l1_k / scale)
        loss_k_list.append(loss_k)
        l1_k_list.append(l1_k)

    loss_all = torch.stack(loss_k_list, dim=-1)      # [B, N, K]
    l1_all = torch.stack(l1_k_list, dim=-1)          # [B, N, K]

    # 关键修改：只用物理 L1 来选赢家！
    # 这样选出来的 best_k，绝对是物理空间上离真值最近的轨迹
    best_k = l1_all.argmin(dim=-1)
    best_loss = loss_all.gather(-1, best_k.unsqueeze(-1)).squeeze(-1)
    reg_loss = best_loss[valid_agent].mean()

    # 置信度统计（只算有效 agent）
    conf_probs = conf_logits.softmax(dim=-1)         # [B, N, K]
    best_conf = conf_probs.gather(-1, best_k.unsqueeze(-1)).squeeze(-1)[valid_agent].mean()
    worst_conf = conf_probs.min(dim=-1)[0][valid_agent].mean()
    best_l1 = l1_all.gather(-1, best_k.unsqueeze(-1)).squeeze(-1)[valid_agent].mean()

    # 置信度 CE：独立 criterion，不用 ignore_index=0
    conf_criterion = torch.nn.CrossEntropyLoss()
    if valid_agent.sum() == 0:
        cls_loss = torch.zeros((), device=conf_logits.device)
    else:
        cls_loss = conf_criterion(conf_logits[valid_agent], best_k[valid_agent])
        cls_loss = conf_criterion(conf_logits[valid_agent], best_k[valid_agent])

    final_loss = reg_loss + 1.0 * cls_loss

    # ==================== DEBUG 诊断块 ====================
    if config.get('debug_loss', False):
        with torch.no_grad():
            empty_ratio = 1.0 - valid_agent.float().mean().item()

            v = (t != 0)
            vx_only = (v[..., 0] & (~v[..., 1])).float().mean().item()
            vy_only = (v[..., 1] & (~v[..., 0])).float().mean().item()
            v_both  = (v[..., 0] & v[..., 1]).float().mean().item()

            reg_all = loss_all.min(dim=-1)[0].mean().item()
            reg_valid = loss_all.min(dim=-1)[0][valid_agent].mean().item()

            cls_old = criterion(conf_logits.reshape(-1, K), best_k.reshape(-1)).item()
            cls_new = conf_criterion(conf_logits[valid_agent], best_k[valid_agent]).item()

            k0_ratio = (best_k == 0).float().mean().item()
            k0_valid_ratio = (best_k[valid_agent] == 0).float().mean().item()

            best_conf_valid = conf_probs.gather(-1, best_k.unsqueeze(-1)).squeeze(-1)[valid_agent].mean().item()
            worst_conf_valid = conf_probs.min(dim=-1)[0][valid_agent].mean().item()

            """print(
                f"[LOSS DEBUG] K={K} | empty_agent={empty_ratio:.3f} | "
                f"valid_both={v_both:.3f} x_only={vx_only:.4f} y_only={vy_only:.4f}\n"
                f"           reg_all={reg_all:.4f} reg_valid={reg_valid:.4f} "
                f"(ratio={reg_valid/(reg_all+1e-9):.2f}x)\n"
                f"           cls_old={cls_old:.4f} cls_new={cls_new:.4f}\n"
                f"           best_k=0 ratio(all)={k0_ratio:.3f} (valid)={k0_valid_ratio:.3f}\n"
                f"           best_conf_all={best_conf.item():.3f} best_conf_valid={best_conf_valid:.3f} | "
                f"worst_conf_all={worst_conf.item():.3f} worst_conf_valid={worst_conf_valid:.3f}"
            )"""
    # ======================================================

    return final_loss, best_l1.detach(), best_conf.detach(), worst_conf.detach()
def describe(config):
    """一行摘要，写进日志方便回溯本实验用了什么损失。"""
    if loss_type(config) == 'ce_l1':
        return "loss = CE%s + λ·L1(期望位置)/scale  [λ=%g, scale=%g]" % (
            "(忽略空槽)" if config.get('mask_empty_in_loss', False) else "",
            float(config.get('expect_l1_lambda', 0.3)),
            float(config.get('expect_l1_scale', 50.0)))
    return "loss = CrossEntropy%s" % ("(忽略空槽)" if config.get('mask_empty_in_loss', False) else "")