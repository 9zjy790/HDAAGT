
import torch

from utilz.utils import Find_topk_selected_words, savelog
from utilz.prep import prep_model_input # type: ignore
import numpy as np
import torch
import torch.nn.functional as F

def compute_top1_ade_fde(Pred_target, Target, conf_logits, config):
    Target_real = Target[:, 1:-1, :, config['xy_indx']]
    pred_real = Pred_target[:, 1:-1]
    dist_list = []
    for k in range(pred_real.size(3)):
        probs = pred_real[:, :, :, k].softmax(dim=-1)
        top_v, top_i = torch.topk(probs, k=5, dim=-1)
        pred_xy = (top_i * top_v).sum(-1) / top_v.sum(-1)
        dist = torch.norm(pred_xy - Target_real, dim=-1)
        dist_list.append(dist)
    dist_all = torch.stack(dist_list, dim=-1)
    ade_k = dist_all.mean(dim=1)
    fde_k = dist_all[:, -1, :, :]

    best_k_conf = conf_logits.argmax(dim=-1)
    top1_ade = ade_k.gather(-1, best_k_conf.unsqueeze(-1)).squeeze(-1)
    top1_fde = fde_k.gather(-1, best_k_conf.unsqueeze(-1)).squeeze(-1)

    valid_agent = (Target_real[:, :, :, 0].abs().sum(dim=1) > 0)
    if valid_agent.sum() > 0:
        return top1_ade[valid_agent].mean().item(), top1_fde[valid_agent].mean().item()
    return 0.0, 0.0

def test_model(model, test_loader, config):
    sos = config['sos']
    eos = config['eos']
    savelog("Starting testing phase", config['ct'])
    model.eval()
    Avg_ADE, Avg_FDE, test_size = 0, 0, 0
    
    import numpy as np # 确保顶部有这行
    
    with torch.no_grad():
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        
        # === 循环开始 ===
        for Scene, Target, Adj_Mat_Scene in test_loader:
            for idx in config['xy_indx']:
                Scene[:, :, :, idx] = torch.clamp(Scene[:, :, :, idx], 0, config['output_dict_size'] - 1)
            Target = torch.clamp(Target, 0, config['output_dict_size'] - 1)

            Scene, Scene_mask, Adj_Mat, Target = prep_model_input(Scene, Adj_Mat_Scene, Target, sos, eos, config)

            Pred_target, conf_logits = model(Scene, Scene_mask, Adj_Mat)

            # === 照妖镜：只打印第一批次 ===
            if test_size == 0:
                print("\n" + "="*60)
                conf_probs = conf_logits[0, 0].softmax(dim=-1).cpu().numpy()
                real_end = Target[0, 1:-1, 0, :][-1].cpu().numpy()
                print(f"【真实终点】: X={real_end[0]:.1f}, Y={real_end[1]:.1f}")
                print("-" * 60)
                K = Pred_target.size(3)
                for k in range(K):
                    probs = Pred_target[0, 1:-1, 0, k][-1].softmax(dim=-1)
                    top_v, top_i = torch.topk(probs, k=5, dim=-1)
                    pred_end = (top_i * top_v).sum(-1) / top_v.sum(-1)
                    pred_end = pred_end.cpu().numpy()
                    err = np.linalg.norm(pred_end - real_end)
                    print(f"【轨迹{k}终点】: X={pred_end[0]:.1f}, Y={pred_end[1]:.1f} | "
                          f"置信度: {conf_probs[k]:.3f} | 误差: {err:.1f}")
                print("="*60 + "\n")

            top1_ade, top1_fde = compute_top1_ade_fde(Pred_target, Target, conf_logits, config)
            Avg_ADE += top1_ade
            Avg_FDE += top1_fde
            test_size += Scene.size(0)
            print(f"[TEST DBG] top1_ade={top1_ade:.4f}, top1_fde={top1_fde:.4f}, "
                  f"Avg_ADE={Avg_ADE:.4f}, test_size={test_size}")

        end_event.record()
        torch.cuda.synchronize()
        n_batches = max(len(test_loader), 1)
        avg_ADE = Avg_ADE / n_batches
        avg_FDE = Avg_FDE / n_batches
        savelog(f"Test done. #samples={test_size}, ADE={avg_ADE:.2f}, FDE={avg_FDE:.2f}", config['ct'])
        return None, avg_ADE, avg_FDE