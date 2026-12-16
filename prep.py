import torch

from models.modules import attach_sos_eos, create_src_mask


def prep_model_input(Scene, Adj_Mat_Scene,Target, sos, eos, config): # 数据输入预处理
    # 1. Scene 处理：只加了 sos/eos
    Scene = attach_sos_eos(Scene, sos, eos) 
    # 2. 邻接矩阵处理：只加了边界
    Adj_Mat = torch.cat((torch.ones_like(Adj_Mat_Scene[:,:1]), Adj_Mat_Scene, torch.ones_like(Adj_Mat_Scene[:,:1])), dim=1)
    # 3. Mask 处理：只根据 Scene 生成
    Scene_mask = create_src_mask(Scene) 
    # 4. Target 处理：独立处理，只给 Target 加了 sos/eos
    Target = attach_sos_eos(Target[:,:,:, config['xy_indx']], sos[:, config['xy_indx']], eos[:,config['xy_indx']])
    return Scene, Scene_mask, Adj_Mat, Target
