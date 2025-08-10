from transformers import TFAutoModelForSequenceClassification, AutoTokenizer

# Загрузка модели и токенизатора (скачает файлы автоматически, если их нет локально)
model = TFAutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")

# Экспорт в SavedModel формат (директория, например, 'finbert_saved_model')
model.save('finbert_saved_model', save_format='tf')