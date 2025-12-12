import multiprocessing

# Количество воркеров
workers = multiprocessing.cpu_count() * 2 + 1
worker_class = "uvicorn.workers.UvicornWorker"

# Параметры воркеров
worker_connections = 1000
timeout = 30
keepalive = 2

# Логирование
accesslog = "-"  # stdout
errorlog = "-"   # stdout
loglevel = "info"

# Безопасность
limit_request_line = 4096
limit_request_fields = 100

# Перезагрузка
max_requests = 1000
max_requests_jitter = 50