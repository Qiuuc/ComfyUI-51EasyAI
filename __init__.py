# ComfyUI-51EasyAI — 51EasyAI API 服务节点(从 ComfyUI-Noctyra 拆出,原作 Qiuuc)
# GPL-3.0(见 LICENSE)
#
# 节点:AIConfig(配 base_url/token)、AIImageGenerator(文生图/图生图)、
#       EasyAIModelSelector / EasyAIResolutionSelector / EasyAIAspectRatioSelector / EasyAIImageEditor
try:
    from .easyai_api import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
except Exception as _e:
    print(f"\033[34m[51EasyAI]\033[0m \033[91m加载失败\033[0m: {_e}")
    NODE_CLASS_MAPPINGS = {}
    NODE_DISPLAY_NAME_MAPPINGS = {}

__version__ = "1.0.0"
print(f"\033[34m[51EasyAI]\033[0m v{__version__} \033[92m已加载\033[0m {len(NODE_CLASS_MAPPINGS)} 个节点")

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
