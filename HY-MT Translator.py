import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import folder_paths
import comfy.model_management

# ============================================================================
# ЯЗЫКИ
# ============================================================================

LANGUAGES = [
    "Russian", "English", "Chinese", "French", "Spanish", "German", 
    "Japanese", "Korean", "Arabic", "Italian", "Portuguese", 
    "Turkish", "Thai", "Vietnamese", "Polish", "Dutch"
]

# ============================================================================
# КЭШ МОДЕЛИ
# ============================================================================

_model = None
_tokenizer = None
_model_path = None

_original_unload = comfy.model_management.unload_all_models

def _patched_unload():
    global _model, _tokenizer, _model_path
    _model = None
    _tokenizer = None
    _model_path = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _original_unload()

comfy.model_management.unload_all_models = _patched_unload

# ============================================================================
# НОДА ПЕРЕВОДЧИКА
# ============================================================================

class HY_MT_Translator:
    """Простой переводчик HY-MT1.5 (только safetensors)"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"multiline": True, "default": "", "tooltip": "Текст для перевода"}),
                "target_language": (LANGUAGES, {"default": "Russian", "tooltip": "На какой язык перевести"}),
                "model_path": ("STRING", {"default": "", "tooltip": "Путь к папке с моделью (например: I:/models/HY-MT1.5)"}),
                "keep_model_loaded": ("BOOLEAN", {"default": False, "tooltip": "Оставлять модель в памяти после перевода"}),
            }
        }
    
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("translated_text",)
    FUNCTION = "translate"
    CATEGORY = "translation"
    
    def translate(self, text: str, target_language: str, model_path: str, keep_model_loaded: bool) -> tuple:
        global _model, _tokenizer, _model_path
        
        if not text:
            return ("[ERROR] Текст не введён",)
        
        if not model_path:
            return ("[ERROR] Укажите путь к папке с моделью",)
        
        # Принудительная перезагрузка если путь изменился
        if _model_path != model_path:
            keep_model_loaded = False  # Путь изменился - перезагружаем
        
        # Выгружаем модель если не нужно держать в памяти
        if not keep_model_loaded and _model is not None:
            print("[HY-MT] Выгружаем модель из памяти")
            _model = None
            _tokenizer = None
            _model_path = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        # Загружаем модель (если ещё не загружена)
        if _model is None:
            try:
                print(f"[HY-MT] Загрузка модели из {model_path}")
                _tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
                _model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    device_map="auto",
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True
                )
                _model.eval()
                _model_path = model_path
                print("[HY-MT] Модель загружена")
            except Exception as e:
                return (f"[ERROR] Ошибка загрузки: {str(e)}",)
        
        # Перевод
        try:
            messages = [{"role": "user", "content": f"Translate into {target_language}: {text}"}]
            
            # Двухэтапный подход
            prompt = _tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = _tokenizer(prompt, return_tensors="pt").input_ids
            inputs = inputs.to(_model.device)
            
            with torch.no_grad():
                outputs = _model.generate(
                    inputs,
                    max_new_tokens=256,
                    do_sample=True,
                    temperature=0.7,
                )
            
            result = _tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True)
            return (result.strip(),)
            
        except Exception as e:
            return (f"[ERROR] Ошибка перевода: {str(e)}",)


# Регистрация
NODE_CLASS_MAPPINGS = {
    "HY-MT Translator": HY_MT_Translator,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HY-MT Translator": "🌐 HY-MT Translator",
}