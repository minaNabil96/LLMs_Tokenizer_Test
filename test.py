# lightweight_tokenizer_test.py
from transformers import AutoTokenizer
import pandas as pd
import warnings

warnings.filterwarnings("ignore")

# Russian scientific text sample
RUSSIAN_TEXT = """
## Влияние микропластика на морские экосистемы: комплексный анализ

### Введение

**Микропластик** — одна из наиболее острых экологических проблем современности. Фрагменты пластика размером менее 5 мм проникают во все уровни морских пищевых цепей, оказывая комплексное воздействие на биоту.

### Механизмы воздействия

* **Физическое загрязнение** водных сред
* **Химическое загрязнение** через адсорбцию токсичных веществ
* **Биологическое воздействие** на живые организмы

### Последствия для экосистем

1. **Пищевая цепь**:
* Накопление микропластика в организмах
* Трофическая передача загрязнителя
* Нарушение пищевых взаимодействий

2. **Популяции**:
* Снижение репродуктивной функции
* Изменение поведения организмов
* Снижение биоразнообразия

3. **Экосистемные процессы**:
* Нарушение биогеохимических циклов
* Изменение продуктивности
* Деградация местообитаний

### Методы исследования

* **Мониторинг** содержания микропластика
* **Экспериментальные исследования** воздействия
* **Моделирование** распространения загрязнителя
* **Статистический анализ** полученных данных

### Рекомендации

1. **Профилактические меры**:
* Сокращение производства одноразового пластика
* Улучшение систем утилизации
* Развитие альтернативных материалов

2. **Контрольные мероприятия**:
* Регулярный мониторинг
* Оценка рисков
* Разработка нормативов

3. **Исследовательские задачи**:
* Изучение долгосрочных эффектов
* Разработка методов очистки
* Оценка экономических последствий
"""

# Lightweight models only (small downloads)
MODELS = {
    # Russian specialized models
    "sberbank-ai/ruBERT-base": "RuBERT (Sberbank)",
    "DeepPavlov/rubert-base-cased": "RuBERT (DeepPavlov)",
    "ai-forever/rugpt3large_based_on_gpt2": "RuGPT-3 Large",
    "ai-forever/rugpt3small_based_on_gpt2": "RuGPT-3 Small",
    "yandex/YandexGPT-5-Lite-8B-instruct": "YandexGPT-5 Lite 8B",
    # Multilingual models
    "bert-base-multilingual-cased": "mBERT",
    "xlm-roberta-base": "XLM-RoBERTa Base",
    "xlm-roberta-large": "XLM-RoBERTa Large",
    # Latest Qwen models
    "Qwen/Qwen2.5-7B-Instruct": "Qwen 2.5 7B",
    "Qwen/Qwen2.5-0.5B-Instruct": "Qwen 2.5 0.5B",
    # Latest Mistral models
    "mistralai/Mistral-7B-Instruct-v0.3": "Mistral 7B v0.3",
    "mistralai/Mixtral-8x7B-Instruct-v0.1": "Mixtral 8x7B",
}


def quick_test(text: str):
    """Quick test with minimal models"""
    results = []

    for model_id, name in MODELS.items():
        print(f"⏳ Loading {name}...")
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            tokens = tokenizer.encode(text)

            results.append(
                {
                    "Model": name,
                    "Tokens": len(tokens),
                    "Characters": len(text),
                    "Chars/Token": f"{len(text)/len(tokens):.2f}",
                    "Vocab Size": f"{tokenizer.vocab_size:,}",
                }
            )
            print(f"✅ {len(tokens)} tokens\n")
        except Exception as e:
            print(f"❌ Failed: {e}\n")

    return pd.DataFrame(results)


if __name__ == "__main__":
    print("🚀 Quick Tokenization Test\n")
    df = quick_test(RUSSIAN_TEXT)
    print("\n", df.to_string(index=False))
    df.to_csv("results.csv", index=False)
    print("\n💾 Saved to: results.csv")
