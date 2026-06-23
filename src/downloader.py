import os
import urllib.request
import config

def download_superres_models():
    """Скачивание моделей для сверхразрешения в папку, указанную в конфигурации"""
    os.makedirs(config.MODELS_DIR, exist_ok=True)

    models = {
        "EDSR_x4.pb": "https://github.com",
        "ESPCN_x4.pb": "https://github.com",
        "FSRCNN_x4.pb": "https://github.com",
        "LapSRN_x8.pb": "https://github.com"
    }
    
    downloaded_models = []
    for model_name, url in models.items():
        full_model_path = os.path.join(config.MODELS_DIR, model_name)
        
        if not os.path.exists(full_model_path):
            print(f"Скачивание {model_name}...")
            try:
                opener = urllib.request.build_opener()
                opener.addheaders = [('User-agent', 'Mozilla/5.0')]
                urllib.request.install_opener(opener)
                urllib.request.urlretrieve(url, full_model_path)
                
                if os.path.exists(full_model_path) and os.path.getsize(full_model_path) > 1000:
                    downloaded_models.append(full_model_path)
                    print(f"✓ Успешно скачан: {model_name}")
                else:
                    if os.path.exists(full_model_path):
                        os.remove(full_model_path)
            except Exception as e:
                print(f"✗ Ошибка скачивания {model_name}: {e}")
                if os.path.exists(full_model_path):
                    os.remove(full_model_path)
        else:
            downloaded_models.append(full_model_path)
    
    return downloaded_models
