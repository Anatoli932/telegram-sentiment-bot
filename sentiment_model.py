import torch
import numpy as np
from typing import Tuple, Dict, Any
import time
import logging
from functools import lru_cache

# Настройка логирования
logger = logging.getLogger(__name__)

class OptimizedSentimentAnalyzer:
    """Оптимизированный анализатор тональности для серверного использования"""
    
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Используется устройство: {self.device}")
        
        # Загружаем модель в зависимости от доступных ресурсов
        if self.device.type == "cuda":
            self.model = self._load_fast_model()
        else:
            self.model = self._load_lightweight_model()
            
        self.model.to(self.device)
        self.model.eval()
        
        # Кэш для часто встречающихся фраз
        self.cache = {}
        self.cache_size = 1000
        
        # Статистика
        self.stats = {
            "total_requests": 0,
            "cache_hits": 0,
            "avg_time": 0
        }
    
    def _load_lightweight_model(self):
        """Загружает легковесную модель для CPU"""
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            # Используем очень легкую модель для CPU
            model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
            logger.info(f"Загрузка легкой модели: {model_name}")
            
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSequenceClassification.from_pretrained(model_name)
            return model
        except Exception as e:
            logger.error(f"Ошибка загрузки модели: {e}")
            return self._create_fallback_model()
    
    def _load_fast_model(self):
        """Загружает быструю модель для GPU"""
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            # Более точная модель для GPU
            model_name = "distilbert-base-uncased-finetuned-sst-2-english"
            logger.info(f"Загрузка быстрой модели: {model_name}")
            
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSequenceClassification.from_pretrained(model_name)
            return model
        except Exception as e:
            logger.error(f"Ошибка загрузки модели: {e}")
            return self._create_fallback_model()
    
    def _create_fallback_model(self):
        """Создает простую модель для fallback"""
        logger.warning("Используется fallback модель")
        
        # Простая токенизация для fallback
        class SimpleTokenizer:
            def __call__(self, text, **kwargs):
                return {"input_ids": [1], "attention_mask": [1]}
        
        self.tokenizer = SimpleTokenizer()
        
        # Простая модель всегда возвращает нейтральный результат
        class SimpleModel:
            def eval(self):
                pass
            def to(self, device):
                return self
            def __call__(self, **kwargs):
                class Output:
                    logits = torch.tensor([[0.0, 0.0]])
                return Output
        
        return SimpleModel()
    
    @lru_cache(maxsize=1000)
    def _get_cached_prediction(self, text_hash: int) -> Tuple[str, float]:
        """Получает предсказание из кэша"""
        start_time = time.time()
        
        # Токенизация
        inputs = self.tokenizer(
            text_hash,  # Здесь должен быть текст, но для примера используем hash
            return_tensors="pt",
            truncation=True,
            max_length=128,
            padding=True
        )
        
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Инференс
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Обработка результатов
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        probs = probs.cpu().numpy()[0]
        
        # Для бинарной классификации
        if len(probs) == 2:
            sentiment = "positive" if probs[1] > probs[0] else "negative"
            confidence = max(probs)
        else:
            # Для мультиклассовой
            sentiment_idx = np.argmax(probs)
            confidence = probs[sentiment_idx]
            sentiment = "positive" if sentiment_idx > len(probs) // 2 else "negative"
        
        return sentiment, float(confidence)
    
    def predict(self, text: str) -> Tuple[str, float, Dict[str, Any]]:
        """
        Предсказывает тональность текста с оптимизациями
        
        Возвращает: (sentiment, confidence, stats)
        """
        start_time = time.time()
        self.stats["total_requests"] += 1
        
        # Проверка кэша
        text_hash = hash(text[:100])  # Хэшируем первые 100 символов
        if text_hash in self.cache:
            self.stats["cache_hits"] += 1
            sentiment, confidence = self.cache[text_hash]
            analysis_time = time.time() - start_time
            
            # Обновляем кэш (LRU)
            self.cache[text_hash] = (sentiment, confidence)
            return sentiment, confidence, {
                "analysis_time": analysis_time,
                "cache_hit": True,
                "model_type": "cached"
            }
        
        try:
            # Токенизация
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=128,
                padding=True
            )
            
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Инференс
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            # Обработка результатов
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            probs = probs.cpu().numpy()[0]
            
            # Определение тональности
            if len(probs) == 2:
                sentiment = "positive" if probs[1] > probs[0] else "negative"
                confidence = max(probs)
            else:
                sentiment_idx = np.argmax(probs)
                confidence = probs[sentiment_idx]
                sentiment = "positive" if sentiment_idx > len(probs) // 2 else "negative"
            
            analysis_time = time.time() - start_time
            
            # Сохраняем в кэш
            if len(self.cache) >= self.cache_size:
                # Удаляем самый старый элемент
                self.cache.pop(next(iter(self.cache)))
            self.cache[text_hash] = (sentiment, confidence)
            
            # Обновляем статистику
            self.stats["avg_time"] = (
                (self.stats["avg_time"] * (self.stats["total_requests"] - 1) + analysis_time) 
                / self.stats["total_requests"]
            )
            
            return sentiment, confidence, {
                "analysis_time": analysis_time,
                "cache_hit": False,
                "model_type": "ml_model"
            }
            
        except Exception as e:
            logger.error(f"Ошибка при анализе: {e}")
            # Fallback на простую эвристику
            return self._fallback_predict(text, start_time)
    
    def _fallback_predict(self, text: str, start_time: float) -> Tuple[str, float, Dict[str, Any]]:
        """Простая эвристическая оценка как fallback"""
        text_lower = text.lower()
        
        positive_words = {
            'good', 'great', 'excellent', 'positive', 'happy', 'joy', 
            'love', 'like', 'wonderful', 'best', 'nice', 'awesome',
            'хорош', 'отличн', 'прекрасн', 'замечательн', 'рад', 'счастлив',
            'успех', 'победа', 'выигрыш', 'прибыль', 'рост'
        }
        
        negative_words = {
            'bad', 'terrible', 'awful', 'negative', 'sad', 'angry',
            'hate', 'worst', 'horrible', 'poor', 'плох', 'ужасн',
            'кошмарн', 'грустн', 'зл', 'ненави', 'потер', 'проигрыш',
            'убыток', 'падени', 'кризис'
        }
        
        pos_count = sum(1 for word in positive_words if word in text_lower)
        neg_count = sum(1 for word in negative_words if word in text_lower)
        
        if pos_count > neg_count:
            sentiment = "positive"
            confidence = min(0.5 + pos_count / 20, 0.9)
        elif neg_count > pos_count:
            sentiment = "negative"
            confidence = min(0.5 + neg_count / 20, 0.9)
        else:
            sentiment = "positive"
            confidence = 0.5
        
        analysis_time = time.time() - start_time
        
        return sentiment, confidence, {
            "analysis_time": analysis_time,
            "cache_hit": False,
            "model_type": "heuristic_fallback"
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """Возвращает статистику работы анализатора"""
        return {
            **self.stats,
            "cache_size": len(self.cache),
            "cache_hit_rate": self.stats["cache_hits"] / max(self.stats["total_requests"], 1),
            "device": str(self.device)
        }


# Глобальный экземпляр анализатора
sentiment_analyzer = OptimizedSentimentAnalyzer()