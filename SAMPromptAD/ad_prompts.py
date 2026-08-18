# 类别统一映射（如果不需要映射，可省略或简写为自身）
class_mapping = {
    "gangguan": "steel pipe"   # steel pipe 为 钢管gangguan 的英文解释
}
"""
   属于 Normal Prompt (NP) 的组成部分，用于从类别名(如“gangguan”)生成 正常语义描述："a photo of a steel pipe"
    → normal_prompt = "a photo of a steel pipe"
"""


# 通用异常模板（可选，用于通用提示词）
state_anomaly = [
                "damaged {}",
                 "flawed {}",
                 "defective {}", #这个是新增的
                 "abnormal {}",
                 "imperfect {}",
                 "blemished {}", 
                 "cracked {}",  # 这个是新增的
                 "stained {}", # 这个是新增的
                 "{} with flaw",
                 "{} with defect",
                 "{} with damage",
                 "{} with stain", # 这个是新增的
                 #"{} with stoma", # 这个是新增的
                 #"{} with pores",  # 这个是新增的
                 "{} with crack" # 这个是新增的
                 ]

abnormal_state0 = ['damaged {}',
                   #'broken {}',
                   'flawed {}',# 这个是新增的
                   'cracked {}',  # 这个是新增的
                   'stained {}', # 这个是新增的
                   '{} with stain', # 这个是新增的
                   '{} with crack', # 这个是新增的
                   #'{} with stoma', # 这个是新增的
                   #'{} with pores', # 这个是新增的
                   '{} with flaw', 
                   '{} with defect',
                   '{} with damage']

"""
   属于 Manual Abnormal Prompt (MAP) 的组成部分，提供了人工编写的异常模板，用于生成异常 prompt:
                                     如 "damaged steel pipe", "cracked steel pipe", "steel pipe with crack" 等
    state_anomaly 是完整模板集合、abnormal_state0 是其简化版（通常用于默认异常构造)。SAMPromptAD 在构建异常语义时，会随机或系统性地选择其中一种模板
"""

class_state_abnormal = {
    'gangguan': ['{} with brighter stains', '{} with edge cracks', '{} with internal cracks', '{} with lighter stains']}

"""
   属于 Manual Abnormal Prompt (MAP) 的“精细化版本”,用于针对 不同子缺陷类别 生成更具体的异常 prompt:
       "steel pipe with brighter stains"、"steel pipe with internal cracks"等
       class-specific manual abnormal prompt,可增强语义区分度
"""