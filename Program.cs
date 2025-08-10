using System;
using System.IO;
using System.Linq;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.TensorFlow;
using Microsoft.ML.Transforms.Text;

namespace SentimentAnalysis
{
    class Program
    {
        // Классы данных
        public class SentimentData
        {
            [LoadColumn(0)]
            public string Text { get; set; }

            [LoadColumn(1), ColumnName("Label")]
            public bool Sentiment { get; set; }  // True - positive, False - negative; добавьте neutral как multiclass
        }

        public class SentimentPrediction : SentimentData
        {
            [ColumnName("PredictedLabel")]
            public bool Prediction { get; set; }

            public float Probability { get; set; }
            public float Score { get; set; }
        }
    }

    static void Main(string[] args)
        {
            var mlContext = new MLContext();

            // Загрузка данных (замените на ваш CSV из Financial PhraseBank)
            var dataPath = "financial_news.csv";  // Колонки: Text, Label (0=negative, 1=neutral, 2=positive)
            var data = mlContext.Data.LoadFromTextFile<SentimentData>(dataPath, separatorChar: ',', hasHeader: true);

            // Пайплайн: Токенизация + Featurize + TF модель
            //var pipeline = mlContext.Transforms.Text.FeaturizeText("Features", nameof(SentimentData.Text))
            //    .Append(mlContext.BinaryClassification.Trainers.LbfgsLogisticRegression());  // Или используйте TF

            // Для TF интеграции: Импортируйте модель (скачайте FinBERT как TF SavedModel)
            // var tfModelPath = "path/to/finbert_saved_model";
            // pipeline = mlContext.Transforms.ApplyTensorFlowModel(tfModelPath);

            // Тренировка (для multiclass - используйте OneVsAll)
            var model = pipeline.Fit(data);

            // Предсказание на примере длинного финансового текста
            var engine = mlContext.Model.CreatePredictionEngine<SentimentData, SentimentPrediction>(model);
            var sample = new SentimentData { Text = "Компания XYZ сообщила о рекордных убытках из-за рыночных колебаний, но ожидает роста в следующем квартале." };  // Длинный отчет здесь
            var prediction = engine.Predict(sample);

            Console.WriteLine($"Text: {sample.Text}");
            Console.WriteLine($"Sentiment: {(prediction.Prediction ? "Positive" : "Negative")} (Probability: {prediction.Probability})");  // Адаптируйте для neutral
        }
}

