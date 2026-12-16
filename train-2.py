import torch
from utilz.utils import savelog
from utilz.prep import prep_model_input        # type: ignore
from utilz.losses import multimodal_loss_ce_l1
from test import test_model                

# 评估函数
def compute_min_ade_fde(Pred_target, Target, config, model=None):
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
    
    min_ade_tensor = ade_k.min(dim=-1)[0] 
    min_fde_tensor = fde_k.min(dim=-1)[0] 
    
    valid_agent = (Target_real[:, :, :, 0].abs().sum(dim=1) > 0)
    
    if valid_agent.sum() > 0:
        min_ade = (min_ade_tensor * valid_agent).sum() / valid_agent.sum()
        min_fde = (min_fde_tensor * valid_agent).sum() / valid_agent.sum()
    else:
        min_ade = torch.tensor(0.0)
        min_fde = torch.tensor(0.0)
        
    return min_ade.item(), min_fde.item()


def train_model(model, optimizer, criterion, scheduler, train_loader, test_loader, config):
    print("Training the model ...")
    patience_limit = config['patience_limit']
    sos = config['sos']
    eos = config['eos']

    train_loss, prev_average_loss, patience= [],  10000000.0, 0
    trainFDE, trainADE = [], []
    Best_Model = []

    for epoch in range(config['epochs']): 
        model.train() 
        epoch_losses, epoch_ADE, epoch_FDE = [], [], []
        epoch_ce, epoch_l1 = [], [] 
        for Scene, Target, Adj_Mat_Scene in train_loader:

            Scene = Scene.to(config['device'])
            Target = Target.to(config['device'])
            Adj_Mat_Scene = Adj_Mat_Scene.to(config['device'])

            optimizer.zero_grad() 
            Scene, Scene_mask, Adj_Mat, Target = prep_model_input(Scene, Adj_Mat_Scene, Target, sos, eos, config)
     
            # 拆包
            traj_out, conf_logits = model(Scene, Scene_mask, Adj_Mat)

            # 计算 Loss
            loss, _l1, best_conf, worst_conf = multimodal_loss_ce_l1(traj_out, conf_logits, Target, config, criterion)
            
            if _l1 is not None:
                epoch_ce.append(best_conf.item())   # 顺手用 epoch_ce 存最优置信度
                epoch_l1.append(_l1.item())
                
            loss.backward() 
            torch.nn.utils.clip_grad_norm_(model.parameters(), config['clip'])
            optimizer.step()

            # 计算评估指标
            with torch.no_grad():
                ADE, FDE = compute_min_ade_fde(traj_out, Target, config, model)
                
            epoch_losses.append(loss.item())
            epoch_ADE.append(ADE) 
            epoch_FDE.append(FDE) 

        trainADE.append(sum(epoch_ADE)/ len(train_loader))
        trainFDE.append(sum(epoch_FDE)/ len(train_loader))
        train_loss.append(sum(epoch_losses) / len(train_loader))
        scheduler.step()

        log = f'Epoch [{epoch+1}/{config["epochs"]}], Loss: {train_loss[-1]:.2f}, ADE: {trainADE[-1]:.3f}, FDE: {trainFDE[-1]:.2f}'
        if epoch_l1: 
            # 打印最优置信度、最差置信度、物理误差
            avg_best_conf = sum(epoch_ce)/len(epoch_ce)
            avg_l1 = sum(epoch_l1)/len(epoch_l1)
            log += f", L1偏差: {avg_l1:.1f}px, 最优轨迹置信度: {avg_best_conf:.3f}, 最差轨迹置信度: {worst_conf.item():.3f}"
        savelog(log, config['ct'])
        
        if train_loss[-1] < prev_average_loss: 
            prev_average_loss = train_loss[-1]  
            patience = 0
            Best_Model = model
        elif patience > patience_limit:
            savelog(f"early stopping, Patience lvl1 , lvl2 {patience}", config['ct'])
            break
        patience += 1

        if config['Test_during_training'] and epoch % 5 == 3: 
            _, ADE, FDE = test_model(model, test_loader, config)
            savelog(f"During Training, Test ADE: {ADE :.2f}, FDE: {FDE :.2f}", config['ct'])
            model.train() 
            
    return Best_Model, train_loss, trainADE, trainFDE

if __name__ == "__main__":
    print("Yohoooo, Ran a Wrong Script!")