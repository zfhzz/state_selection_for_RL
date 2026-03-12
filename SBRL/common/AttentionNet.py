import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict
class ENet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        layers = []
        # 论文对应: E = tanh(S_r * W_E + b_E)
        layers.append(nn.Linear(input_dim, 64))
        layers.append(nn.Tanh())
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

class XNet(nn.Module):
    def __init__(self, out_put_dim):
        super().__init__()
        layers = []
        # 20 -> 32 -> Tanh -> Output
        layers.append(nn.Linear(64, 64))
        layers.append(nn.Tanh())
        layers.append(nn.Linear(64, out_put_dim))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

class YNet(nn.Module):
    def __init__(self, out_put_dim):
        super().__init__()
        layers = []
        #  20 -> 32 -> Tanh -> Output
        layers.append(nn.Linear(64, 64))
        layers.append(nn.Tanh())
        layers.append(nn.Linear(64, out_put_dim))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

class DAFS_AttentionEvaluationModule(nn.Module):
    def __init__(self, seg_state_dict: Dict[str, int]):
        super(DAFS_AttentionEvaluationModule, self).__init__()

        self.seg_state_dict = seg_state_dict

        self.input_dim = sum(seg_state_dict.values())
        self.group_dims = list(seg_state_dict.values())
        self.num_groups = len(self.group_dims)

        print(f"D-AFS Module Initialized: Total Dim={self.input_dim}, Groups={self.num_groups}")

        self.enet = ENet(self.input_dim)
        # XNet/YNet 输出是组的数量
        self.xnet = XNet(self.num_groups)
        self.ynet = YNet(self.num_groups)


    def forward(self,x):
        e=self.enet(x)
        x_score = self.xnet(e)
        y_score = self.ynet(e)

        scores = torch.stack([x_score, y_score], dim=-1)
        probs = F.softmax(scores, dim=-1) #exp(x)/(exp(x)+exp(y))
        group_weights = probs[..., 0]

        expanded_weights_list = []
        for i,dim_size in enumerate(self.group_dims):
            w = group_weights[:,i:i+1]
            w_expanded = w.expand(-1,dim_size)
            expanded_weights_list.append(w_expanded)
        final_feature_weights = torch.cat(expanded_weights_list, dim=1)
        '将权重扩展导原来的维度'
        return final_feature_weights,group_weights

class DAFS_full_state_AttentionEvaluationModule(nn.Module):
    def __init__(self,seg_state_dict: Dict[str, int]):
        super(DAFS_full_state_AttentionEvaluationModule, self).__init__()
        self.seg_state_dict = seg_state_dict

        self.input_dim = sum(seg_state_dict.values())
        self.output_dim = sum(seg_state_dict.values())
        self.enet = ENet(self.input_dim)
        # XNet/YNet 输出是组的数量
        self.xnet = XNet(self.output_dim)
        self.ynet = YNet(self.output_dim)
        print("全连接网络初始化完毕")

    def forward(self,x):
        e=self.enet(x)
        x_score = self.xnet(e)
        y_score = self.ynet(e)
        scores = torch.stack([x_score, y_score], dim=-1)
        probs = F.softmax(scores, dim=-1)
        final_feature_weights = probs[..., 0]
        return final_feature_weights, final_feature_weights


'SAN论文当中的attention网络'
class SAN_AttentionEvaluationModule(nn.Module):
    def __init__(self,seg_state_dict: Dict[str,int],num_heads=3):
        super(SAN_AttentionEvaluationModule, self).__init__()
        self.seg_dict = seg_state_dict
        self.group_names = list(seg_state_dict.keys())
        self.group_lens = list(seg_state_dict.values())
        self.num_groups = len(self.group_lens)
        self.num_heads = num_heads  # 必须保存这个变量
        print(f"SAN Init: Groups={self.num_groups}, Heads={num_heads}")
        # 压缩层
        self.compressors = nn.ModuleList([
            nn.Linear(dim_len, 1) for dim_len in self.group_lens
        ])
        # SAN 权重矩阵 [Heads, Groups, Groups]
        self.W_latt = nn.Parameter(torch.randn(num_heads, self.num_groups, self.num_groups))
        self.b_latt = nn.Parameter(torch.zeros(num_heads, self.num_groups))

    def _expand_to_original_dim(self, group_weights):
        expanded_list = []
        has_batch = group_weights.dim() == 2
        for i, length in enumerate(self.group_lens):
            if has_batch:
                w = group_weights[:, i:i + 1]
                w_exp = w.expand(-1, length)
            else:
                # Global: [Groups] -> 切片 -> [1]
                w = group_weights[i:i + 1]
                # 扩展 -> [Length]
                w_exp = w.expand(length)

            expanded_list.append(w_exp)

        return torch.cat(expanded_list, dim=-1)

    def forward(self,x):
        batch_size = x.shape[0]
        group_reprs = []
        start_idx = 0

        for i,length in enumerate(self.group_lens):
            end_idx = start_idx + length
            group_input = x[:, start_idx:end_idx]
            compressed = self.compressors[i](group_input)
            group_reprs.append(compressed)
            start_idx = end_idx
        # ==========================================
        # Step 2: Local Attention (组间动态交互)
        # ==========================================
        # 公式: softmax(W * V + b)
        # V: [Batch, 3] -> 升维 [Batch, 1, 3]
        V = torch.cat(group_reprs, dim=1)
        V_exp = V.unsqueeze(1).unsqueeze(2)
        V_exp = V_exp.expand(-1, self.num_heads, -1, -1)
        W_T = self.W_latt.transpose(-1, -2)
        local_logits = torch.matmul(V_exp, W_T)
        # 4. 加偏置 (b: [Heads, Groups]) -> 广播加到最后一维
        local_logits = local_logits + self.b_latt.unsqueeze(0).unsqueeze(2)
        local_logits = local_logits.squeeze(2)  # -> [Batch, Heads, Groups]
        local_att_dist = F.softmax(local_logits, dim=-1)
        local_group_weights = local_att_dist.mean(dim=1)
        # ==========================================
        # Step 3: Global Attention (静态重要性)
        # ==========================================
        # 提取 3x3 矩阵的对角线 -> [Heads, 3]
        global_logits = torch.diagonal(self.W_latt, dim1=-2, dim2=-1)
        # Softmax & Mean Heads -> [3]
        global_group_weights = F.softmax(global_logits, dim=-1).mean(dim=0)
        final_local_weights = self._expand_to_original_dim(local_group_weights)
        final_global_weights = self._expand_to_original_dim(global_group_weights)
        return local_group_weights,global_group_weights,final_local_weights,final_global_weights



