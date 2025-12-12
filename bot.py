import os
import time
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes

load_dotenv()

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
if not TOKEN:
    print("❌ Ошибка: Создайте файл .env с TELEGRAM_BOT_TOKEN=ваш_токен")
    exit(1)

print(f"✅ Токен загружен: {TOKEN[:10]}...")

class SimpleAnalyzer:
    def analyze(self, text):
        text = text.lower()
        good = any(w in text for w in ['good', 'great', 'nice', 'отлич', 'хорош', 'рад'])
        bad = any(w in text for w in ['bad', 'terrible', 'poor', 'плох', 'ужас', 'груст'])
        
        if good and not bad:
            return "ХОРОШАЯ", 0.9
        elif bad and not good:
            return "ПЛОХАЯ", 0.9
        elif good and bad:
            if text.count('но') > 0 or text.count('but') > 0:
                return "НЕЙТРАЛЬНАЯ", 0.5
            return "ХОРОШАЯ", 0.6 if good > bad else "ПЛОХАЯ", 0.6
        else:
            return "НЕЙТРАЛЬНАЯ", 0.5

analyzer = SimpleAnalyzer()

async def start(update: Update, context):
    await update.message.reply_text("Отправьте текст для анализа тональности!")

async def handle(update: Update, context):
    start_time = time.time()
    text = update.message.text
    
    result, confidence = analyzer.analyze(text)
    
    if result == "ХОРОШАЯ":
        response = f"✅ {result} НОВОСТЬ"
    elif result == "ПЛОХАЯ":
        response = f"❌ {result} НОВОСТЬ"
    else:
        response = f"⚪ {result}"
    
    time_ms = (time.time() - start_time) * 1000
    
    await update.message.reply_text(
        f"{response}\n"
        f"Уверенность: {confidence*100:.0f}%\n"
        f"Время: {time_ms:.1f} мс"
    )

def main():
    print("🚀 Запуск простого бота...")
    
    app = Application.builder().token(TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT, handle))
    
    print("✅ Бот запущен!")
    print("ℹ️  Отправьте /start в Telegram")
    
    app.run_polling()

if __name__ == "__main__":
    main()