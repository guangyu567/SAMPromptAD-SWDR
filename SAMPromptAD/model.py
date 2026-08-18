import torch
import random
import torch.nn as nn
from . import CLIPAD
from torch.nn import functional as F
from .ad_prompts import *
from PIL import Image
from scipy.ndimage import gaussian_filter

from .CLIPAD import SimpleTokenizer as _Tokenizer

# <-- NEW import: utils_sam wrapper -->
from .utils_sam import OfficialSAMWrapper, masks_to_region_features, region_contrastive_loss

_tokenizer = _Tokenizer() 

# 视觉编码器（Vision Encoder） 的可选骨干网络, 用于加载合适的 ViT 模型
valid_backbones = ['ViT-B-16-plus-240', "ViT-B-16"] 
valid_pretrained_datasets = ['laion400m_e32'] 

from torchvision import transforms


mean_train = [0.48145466, 0.4578275, 0.40821073] 
std_train = [0.26862954, 0.26130258, 0.27577711]


def _convert_to_rgb(image):
    return image.convert('RGB')  # 保证输入统一为三通道 RGB 格式，以兼容 ViT 

# PromptLearner 模块 , 为每个类别动态生成可学习的 Prompt（提示词向量），包括 “正常提示 (Normal Prompt)” 和 “异常提示 (Abnormal Prompt)
class PromptLearner(nn.Module):
    def __init__(self, n_ctx, n_pro, n_ctx_ab, n_pro_ab, classname, clip_model, pre):
        super().__init__()

        # 指定向量精度（半精度 / 单精度），保证和 CLIP 模型权重一致
        dtype = torch.float16 if pre == 'fp16' else torch.float32

        # 构建“异常语义模板池” 
        state_anomaly1 = state_anomaly + class_state_abnormal[classname]  # 如：cracked steel pipe

        if classname in class_mapping:
            classname = class_mapping[classname] 

        ctx_dim = clip_model.ln_final.weight.shape[0]

        # random initialization 随机初始化 可学习上下文向量
        normal_ctx_vectors = torch.empty(n_pro, n_ctx, ctx_dim, dtype=dtype)
        abnormal_ctx_vectors = torch.empty(n_pro_ab, n_ctx_ab, ctx_dim, dtype=dtype)

        nn.init.normal_(normal_ctx_vectors, std=0.02)
        nn.init.normal_(abnormal_ctx_vectors, std=0.02)
        
        normal_prompt_prefix = " ".join(["N"] * n_ctx)
        abnormal_prompt_prefix = " ".join(["A"] * n_ctx_ab)

        # 注册可学习参数  这两组参数会 被优化器更新（即 Prompt 是可以学习的）
        self.normal_ctx = nn.Parameter(normal_ctx_vectors)  # to be optimized
        self.abnormal_ctx = nn.Parameter(abnormal_ctx_vectors)  # to be optimized

        # normal prompt 构造正常提示
        normal_prompts = [normal_prompt_prefix + " " + classname + "." for _ in range(n_pro)] 

        # abnormal prompt 构造异常提示 （两种异常提示）
        self.n_ab_handle = len(state_anomaly1)      
        abnormal_prompts_handle = [normal_prompt_prefix + " " + state.format(classname) + "." for state in state_anomaly1 for _ in range(n_pro)]    
        abnormal_prompts_learned = [normal_prompt_prefix + " " + abnormal_prompt_prefix + " " + classname + "." for _ in range(n_pro_ab) for _ in range(n_pro)]

        # Tokenize 文本（转数字向量）
        tokenized_normal_prompts = CLIPAD.tokenize(normal_prompts)
        tokenized_abnormal_prompts_handle = torch.cat([CLIPAD.tokenize(p) for p in abnormal_prompts_handle])
        tokenized_abnormal_prompts_learned = torch.cat([CLIPAD.tokenize(p) for p in abnormal_prompts_learned])
        
        # 生成 Token Embedding
        with torch.no_grad():
            normal_embedding = clip_model.token_embedding(tokenized_normal_prompts).type(dtype)
            abnormal_embedding_handle = clip_model.token_embedding(tokenized_abnormal_prompts_handle).type(dtype)
            abnormal_embedding_learned = clip_model.token_embedding(tokenized_abnormal_prompts_learned).type(dtype)
        
        # 提取并注册前后缀（不可学习部分）  CLIP 的每个句子结构：[SOS] [Context tokens] [Class name tokens] [EOS]
        self.register_buffer("normal_token_prefix", normal_embedding[:, :1, :]) 
        self.register_buffer("normal_token_suffix", normal_embedding[:, 1 + n_ctx:, :]) 

        self.register_buffer("abnormal_token_prefix_handle", abnormal_embedding_handle[:, :1, :]) 
        self.register_buffer("abnormal_token_suffix_handle", abnormal_embedding_handle[:, 1 + n_ctx:, :]) 

        self.register_buffer("abnormal_token_prefix_learned", abnormal_embedding_learned[:, :1, :]) 
        self.register_buffer("abnormal_token_suffix_learned", abnormal_embedding_learned[:, 1 + n_ctx + n_ctx_ab:, :]) 

        # 保存元信息 用于后续构建完整的 prompt embedding
        self.n_pro = n_pro
        self.n_ctx = n_ctx
        self.n_pro_ab = n_pro_ab
        self.n_ctx_ab = n_ctx_ab
        self.tokenized_normal_prompts = tokenized_normal_prompts
        self.tokenized_abnormal_prompts_handle = tokenized_abnormal_prompts_handle
        self.tokenized_abnormal_prompts_learned = tokenized_abnormal_prompts_learned 
        

    def forward(self):  
        # learned normal prompt 可学习的正常提示   类别名 + 可学习上下文  “a photo of a steel pipe”
        normal_ctx = self.normal_ctx

        normal_prefix = self.normal_token_prefix
        normal_suffix = self.normal_token_suffix

        normal_prompts = torch.cat(
            [
                normal_prefix, 
                normal_ctx, 
                normal_suffix,
            ],
            dim=1,
        )
       
        # handle abnormal prompt 模板异常提示   人工提示（ 部分（上下文）可学习 ）  “cracked steel pipe”, “stained steel pipe”
        n_ab_handle = self.n_ab_handle

        n_pro, n_ctx, dim = normal_ctx.shape
        normal_ctx1 = normal_ctx.unsqueeze(0).expand(n_ab_handle, -1, -1, -1).reshape(-1, n_ctx, dim)

        abnormal_prefix_handle = self.abnormal_token_prefix_handle
        abnormal_suffix_handle = self.abnormal_token_suffix_handle

        abnormal_prompts_handle = torch.cat(
            [
                abnormal_prefix_handle,
                normal_ctx1,
                abnormal_suffix_handle,
            ],
            dim=1,
        )
        
        # learned abnormal prompt 可学习异常提示  （ 模型生成异常上下文  异常上下文全可学习 ）  “A1 A2 A3 steel pipe”
        abnormal_prefix_learned = self.abnormal_token_prefix_learned
        abnormal_suffix_learned = self.abnormal_token_suffix_learned
        abnormal_ctx = self.abnormal_ctx
        n_pro_ad, n_ctx_ad, dim_ad = abnormal_ctx.shape
        normal_ctx2 = normal_ctx.unsqueeze(0).expand(self.n_pro_ab, -1, -1, -1).reshape(-1, n_ctx, dim)
        abnormal_ctx = abnormal_ctx.unsqueeze(0).expand(self.n_pro, -1, -1, -1).reshape(-1, n_ctx_ad, dim_ad)

        abnormal_prompts_learned = torch.cat(
            [
                abnormal_prefix_learned, 
                normal_ctx2, 
                abnormal_ctx, 
                abnormal_suffix_learned, 
            ],
            dim=1,
        )
        return normal_prompts, abnormal_prompts_handle, abnormal_prompts_learned 
    
class SAMPromptAD(torch.nn.Module):
    def __init__(self, out_size_h, out_size_w, device, backbone, pretrained_dataset, n_ctx, n_pro, n_ctx_ab, n_pro_ab, class_name,  precision='fp16', **kwargs):
        super(SAMPromptAD, self).__init__() 

        self.shot = kwargs.get('k_shot', 1) 

        self.out_size_h = out_size_h 
        self.out_size_w = out_size_w 
        self.precision = kwargs.get('precision', 'fp16') 
        self.device = device

        # 加载视觉-语言模型
        self.get_model(n_ctx, n_pro, n_ctx_ab, n_pro_ab, class_name, backbone, pretrained_dataset) 

        # -------------------- NEW: OfficialSAM integration config --------------------
        sam_ckpt = kwargs.get('sam_checkpoint', None)
        try:
            self.sam_module = OfficialSAMWrapper(checkpoint_path=sam_ckpt, device=device)
        except Exception as e:
            # If MobileSAM fails to init, set to None and continue (train script will handle)
            #print("[SAMPromptAD] Warning: OfficialSAMWrapper init failed:", e)
            print("[SAMPromptAD] Warning: SAMWrapper init failed:", e)
            self.sam_module = None

        # region-level loss hyperparams
        self.lambda_region = kwargs.get('lambda_region', 0.3)
        self.region_temperature = kwargs.get('region_temperature', 0.07)
        # ---------------------------------------------------------------------------
        
        self.phrase_form = '{}' 
        self.version = 'V1' 
        

        # 图像预处理
        self.transform = transforms.Compose([ 
            transforms.Resize((kwargs['img_resize'], kwargs['img_resize']), Image.BICUBIC),  # 双三次插值放缩到 img_resize × img_resize
            transforms.CenterCrop(kwargs['img_cropsize']),  # 截取中心区域
            _convert_to_rgb,  # 确保图像是 RGB 格式
            transforms.ToTensor(),  
            transforms.Normalize(mean=mean_train, std=std_train)])  

        self.gt_transform = transforms.Compose([ 
            transforms.Resize((kwargs['img_resize'], kwargs['img_resize']), Image.NEAREST), 
            transforms.CenterCrop(kwargs['img_cropsize']),
            transforms.ToTensor()])

    def get_model(self, n_ctx, n_pro, n_ctx_ab, n_pro_ab, class_name, backbone, pretrained_dataset):
        assert backbone in valid_backbones 
        assert pretrained_dataset in valid_pretrained_datasets

        model, _, _ = CLIPAD.create_model_and_transforms(model_name=backbone, pretrained=pretrained_dataset, precision = self.precision)
        tokenizer = CLIPAD.get_tokenizer(backbone)
        model.eval()
        
        self.prompt_learner = PromptLearner(n_ctx, n_pro, n_ctx_ab, n_pro_ab, class_name, model, self.precision)
        self.model = model.to(self.device)
       
        # 初始化特征与网格信息
        self.tokenizer = tokenizer
        self.normal_text_features = None  # 正常 prompt 的文本特征
        self.abnormal_text_features = None  # 异常 prompt 的文本特征
        self.grid_size = model.visual.grid_size  
        self.visual_gallery = None  

        # 注册三个视觉特征库缓冲区
        visual_gallery1 = torch.zeros((self.shot*self.grid_size[0]*self.grid_size[1], self.model.visual.embed_dim))
        self.register_buffer("feature_gallery1", visual_gallery1)

        visual_gallery2 = torch.zeros((self.shot*self.grid_size[0]*self.grid_size[1], self.model.visual.embed_dim))
        self.register_buffer("feature_gallery2", visual_gallery2)

        visual_gallery3 = torch.zeros((self.shot*self.grid_size[0]*self.grid_size[1], self.model.visual.embed_dim))
        self.register_buffer("feature_gallery3", visual_gallery3)
        
        text_features = torch.zeros((2, self.model.visual.output_dim)) 
        self.register_buffer("text_features", text_features)

        if self.precision == 'fp16': # 精度转换（fp16）
            self.feature_gallery1  = self.feature_gallery1.half()
            self.feature_gallery2  = self.feature_gallery2.half()
            self.feature_gallery3 = self.feature_gallery3.half()
            self.text_features  = text_features.half()

        self.tokenized_normal_prompts = self.prompt_learner.tokenized_normal_prompts 
        self.tokenized_abnormal_prompts_handle = self.prompt_learner.tokenized_abnormal_prompts_handle 
        self.tokenized_abnormal_prompts_learned = self.prompt_learner.tokenized_abnormal_prompts_learned 
        self.tokenized_abnormal_prompts = torch.cat([self.tokenized_abnormal_prompts_handle, self.tokenized_abnormal_prompts_learned], dim=0) 

    # 图像编码函数
    @torch.no_grad() 
    def encode_image(self, image: torch.Tensor): 

        if self.precision == "fp16":
            image = image.half() 
        image_features = self.model.encode_image(image) 
        return [f / f.norm(dim=-1, keepdim=True) for f in image_features] 

    # 文本编码函数
    @torch.no_grad()
    def encode_text(self, text: torch.Tensor):  
        text_features = self.model.encode_text(text)
        return text_features

    # 手动文本嵌入编码函数
    def encode_text_embedding(self, text_embedding, original_tokens):  
        text_features = self.model.encode_text_embeddings(text_embedding, original_tokens)
        return text_features
    
     # 构建文本特征库
    @torch.no_grad()
    def build_text_feature_gallery(self): 
        normal_text_embeddings, abnormal_text_embeddings_handle, abnormal_text_embeddings_learned = self.prompt_learner() 
        abnormal_text_embeddings = torch.cat([abnormal_text_embeddings_handle, abnormal_text_embeddings_learned], dim=0)

        if self.version == "V1": # V1 模式
            normal_text_features = self.encode_text_embedding(normal_text_embeddings, self.tokenized_normal_prompts)
            abnormal_text_features = self.encode_text_embedding(abnormal_text_embeddings, self.tokenized_abnormal_prompts)
        elif self.version == "V2": # 逐条 prompt 独立编码 + 归一化 
            normal_text_features = []
            for phrase_id in range(normal_text_embeddings.size()[0]):
                normal_text_feature = self.encode_text_embedding(normal_text_embeddings[phrase_id].unsqueeze(0), self.tokenized_normal_prompts)
                normal_text_feature = normal_text_feature/normal_text_feature.norm(dim=-1, keepdim=True)
                normal_text_features.append(normal_text_feature)
            normal_text_features = torch.cat(normal_text_features, 0).half()
            abnormal_text_features = []
            for phrase_id in range(abnormal_text_embeddings.size()[0]):
                abnormal_text_feature = self.encode_text_embedding(abnormal_text_embeddings[phrase_id].unsqueeze(0), self.tokenized_abnormal_prompts)
                abnormal_text_feature = abnormal_text_feature/abnormal_text_feature.norm(dim=-1, keepdim=True)
                abnormal_text_features.append(abnormal_text_feature)
            abnormal_text_features = torch.cat(abnormal_text_features, 0).half()
        else:
            raise NotImplementedError

        # 计算平均特征向量
        avr_normal_text_features = torch.mean(normal_text_features, dim=0, keepdim=True) 
        avr_abnormal_text_features = torch.mean(abnormal_text_features, dim=0, keepdim=True) 

        # 整体归一化并存储
        text_features_all = torch.cat([normal_text_features, abnormal_text_features], dim=0) 
        text_features_all /= text_features_all.norm(dim=-1, keepdim=True)                    

        avr_normal_text_features = avr_normal_text_features
        avr_abnormal_text_features = avr_abnormal_text_features
        text_features = torch.cat([avr_normal_text_features, avr_abnormal_text_features], dim=0)
        self.text_features.copy_(text_features / text_features.norm(dim=-1, keepdim=True))

    # 构建图像特征库
    # def build_image_feature_gallery(self, features1, features2): 
    #     b1, n1, d1 = features1.shape
    #     self.feature_gallery1.copy_(F.normalize(features1.reshape(-1, d1), dim=-1))

    #     b2, n2, d2 = features2.shape
    #     self.feature_gallery2.copy_(F.normalize(features2.reshape(-1, d2), dim=-1))
    def build_image_feature_gallery(self, features1, features2, features3, core_k: int = 50):
        """
         使用 K-Center Greedy 核心集采样构建 SAMPromptAD 记忆库( M )
         features1, features2, features3: [B_total, N_patch, C]
         core_k: 每张图挑选的核心 patch 数量
        """

        # -------------------- 1. 基本检查 --------------------
        if features1 is None or features2 is None or features3 is None:
            raise ValueError("features1 / features2 / features3 不能为空，请检查 encode_image 返回值")

        B, N, C = features1.shape
        device = features1.device

        # 展平后方便 K-Center
        f1 = features1.reshape(B * N, C) 
        f2 = features2.reshape(B * N, C)
        f3 = features3.reshape(B * N, C)

        # -------------------- 2. K-Center Greedy --------------------
        # 参考：Deep SVDD / PatchCore 核心集算法
        def kcenter_greedy(x, K):
            """
             x: [num_points, C]
             return: 选中的 index: [K]
            """
            num = x.shape[0]

            # step1: 随机选第一个中心
            centers = [torch.randint(0, num, (1,), device=device).item()]

            # 记录每个点到当前中心集的最小距离
            dist = torch.full((num,), float("inf"), device=device)

            for _ in range(1, K):
                # 更新所有点到当前中心集的距离
                last_center = x[centers[-1]].unsqueeze(0)   # [1, C]
                dist = torch.minimum(dist, torch.cdist(x, last_center).squeeze(1))

                # 选择距离最远的点作为下一个中心
                next_center = torch.argmax(dist).item()
                centers.append(next_center)

            return torch.tensor(centers, device=device)

        # K-Center 对 features1 、 features2 和 features3 分别执行
        total_patches = B * N
        select_k = min(core_k * B, total_patches)   # 防止超过 patch 数

        idx1 = kcenter_greedy(f1, select_k)
        idx2 = kcenter_greedy(f2, select_k)
        idx3 = kcenter_greedy(f3, select_k)

        # -------------------- 3. 构建记忆库 M --------------------
        gallery1 = f1[idx1]     # [select_k, C]
        gallery2 = f2[idx2]
        gallery3 = f3[idx3]

        # 归一化
        gallery1 = F.normalize(gallery1, dim=-1)
        gallery2 = F.normalize(gallery2, dim=-1)
        gallery3 = F.normalize(gallery3, dim=-1)

        # 存储到模型
        self.feature_gallery1 = gallery1.detach().clone()   # [K_total, C]
        self.feature_gallery2 = gallery2.detach().clone()
        self.feature_gallery3 = gallery3.detach().clone()

        print(f"[CoreSet] features1: {features1.shape}, features2: {features2.shape}, features3: {features3.shape}")
        print(f"[CoreSet] Selected: {select_k} points for M gallery.")

    def calculate_textual_anomaly_score(self, visual_features, task):  # 基于图文匹配相似度的异常分数（CLIP 文本引导）
        
        t = self.model.logit_scale
        
        N = visual_features[1].shape[0] # 获取批次大小
       

        if task == 'seg':  # 语义分割模式 
            token_features = visual_features[1]
            local_normality_and_abnormality_score = (t * token_features @ self.text_features.T).softmax(dim=-1)
            local_abnormality_score = local_normality_and_abnormality_score[:, :, 1]  
            local_abnormality_score = torch.zeros((N, self.grid_size[0] * self.grid_size[1])) + local_abnormality_score.cpu()
            local_abnormality_score = local_abnormality_score.reshape((N, self.grid_size[0], self.grid_size[1])).unsqueeze(1)
            return local_abnormality_score.detach()

        elif task == 'cls':  # 分类模式 
            global_feature = visual_features[0]  
            global_normality_and_abnormality_score = (t * global_feature @ self.text_features.T).softmax(dim=-1)  
            # 取出异常类别的概率，返回每张图一个异常分数
            global_abnormality_score = global_normality_and_abnormality_score[:, 1]
            global_abnormality_score = global_abnormality_score.cpu()

            return global_abnormality_score.detach().numpy()  # 输出为 numpy 数组形式，形状为 [N]

        else:
            assert 'task error'  # 异常分支保护: 非法任务类型时中止执行

    def calculate_visual_anomaly_score(self, visual_features): 
        N = visual_features[1].shape[0]   # 获取 batch 尺寸

        # 对三个特征库分别计算相似度
        score1, _ = (1.0 - visual_features[2] @ self.feature_gallery1.t()).min(dim=-1)
        score1 /= 2.0
      
        # 与异常视觉库比对
        score2, _ = (1.0 - visual_features[3] @ self.feature_gallery2.t()).min(dim=-1)
        score2 /= 2.0

        # 新增第三个特征库的相似度计算
        score3, _ = (1.0 - visual_features[4] @ self.feature_gallery3.t()).min(dim=-1)
        score3 /= 2.0

        # 融合三个分数（加权平均）
        #score = torch.zeros((N, self.grid_size[0] * self.grid_size[1])) + 0.33 * (score1 + score2 + score3).cpu()  # 平均融合 
        # 加权融合
        score = torch.zeros((N, self.grid_size[0] * self.grid_size[1])) + (0.56 * score1 + 0.28 * score2 + 0.16 * score3).cpu() 
        

        return score.reshape((N, self.grid_size[0], self.grid_size[1])).unsqueeze(1) # 重新整形为热力图格式

    def forward(self, images, task): 
       
        visual_features = self.encode_image(images) 
        if task == 'seg':  
            textual_anomaly_map = self.calculate_textual_anomaly_score(visual_features, 'seg') 
            visual_anomaly_map = self.calculate_visual_anomaly_score(visual_features) 
            anomaly_map = 1. / (1. / textual_anomaly_map + 1. / visual_anomaly_map) 
            anomaly_map = F.interpolate(anomaly_map, size=(self.out_size_h, self.out_size_w), mode='bilinear', align_corners=False)
            am_pix = anomaly_map.squeeze(1).numpy()  
            am_pix_list = [gaussian_filter(am_pix[i], sigma=4) for i in range(am_pix.shape[0])]
            return am_pix_list 

        elif task == 'cls':  # 分支二：分类任务
            textual_anomaly = self.calculate_textual_anomaly_score(visual_features, 'cls') 
            visual_anomaly_map = self.calculate_visual_anomaly_score(visual_features) 
            anomaly_map = F.interpolate(visual_anomaly_map, size=(self.out_size_h, self.out_size_w), mode='bilinear', align_corners=False) 
            am_pix = anomaly_map.squeeze(1).numpy()
            am_pix_list = [am_pix[i] for i in range(am_pix.shape[0])]
            am_img_list = [textual_anomaly[i] for i in range(textual_anomaly.shape[0])]
            return am_img_list, am_pix_list
        else:
            assert 'task error'
    def train_mode(self):
        self.model.train()
    def eval_mode(self):
        self.model.eval()
