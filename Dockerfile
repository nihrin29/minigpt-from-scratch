# The recipe Hugging Face follows to build and run Boop (a Docker "Space").
FROM python:3.11-slim

# Hugging Face runs apps as a normal user with id 1000 (not as the admin "root")
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

# 1. Libraries: PyTorch for CPU only (the free server has no GPU, and this version is much smaller)
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

# 2. My code (the model files are downloaded when the server starts, see download_models.py)
COPY --chown=user . .
# Windows line endings would break the start script on Linux, so remove them
RUN sed -i 's/\r$//' start.sh
USER user

# BOOP_HTTPS=1: the site runs over https (secure cookies). BOOP_PRELOAD=1: load the models at start,
# so the first visitor doesn't wait. PYTHONUNBUFFERED=1: logs appear right away.
ENV BOOP_HTTPS=1 BOOP_PRELOAD=1 PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["bash", "start.sh"]
