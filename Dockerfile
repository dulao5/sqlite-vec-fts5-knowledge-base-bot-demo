# Use an official Python runtime as a parent image
FROM python:3.11-slim

# Set the working directory in the container
WORKDIR /knowledge_base_bot

# 1. Install all required dependencies including build tools
RUN apt-get update && apt-get install -y --no-install-recommends     wget     tar     git     build-essential     gettext-base     libsqlite3-dev     jq     curl     mecab     libmecab-dev     mecab-ipadic-utf8     && rm -rf /var/lib/apt/lists/*     && ldconfig

# Install Rust toolchain for sudachipy
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable

ENV PATH="/root/.cargo/bin:$PATH"

# 2. Build sqlite-vec from source
RUN git clone --depth 1 --branch v0.1.6 https://github.com/asg017/sqlite-vec.git \
    && cd sqlite-vec \
    && make loadable \
    && mkdir -p /usr/local/lib \
    && mv dist/vec0.so /usr/local/lib/ \
    && cd .. \
    && rm -rf sqlite-vec \
    && ldconfig

# 3. Copy requirements.in and generate/install dependencies
COPY requirements.* .
# RUN pip install --no-cache-dir pip-tools && \
#     pip-compile requirements.in && \
RUN pip install --no-cache-dir -r requirements.txt

# Download the spaCy models for experiment directly from GitHub releases
RUN pip install --no-cache-dir     https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl     https://github.com/explosion/spacy-models/releases/download/ja_core_news_sm-3.7.0/ja_core_news_sm-3.7.0-py3-none-any.whl     https://github.com/explosion/spacy-models/releases/download/zh_core_web_sm-3.7.0/zh_core_web_sm-3.7.0-py3-none-any.whl

# 5. Copy the rest of the application's code
COPY . .

# Make port 8501 available
EXPOSE 8501

# Define environment variable
ENV OPENAI_API_KEY=${OPENAI_API_KEY}
ENV MECABRC /etc/mecabrc

# Run the Streamlit app
CMD ["streamlit", "run", "app/main.py", "--server.port=8501", "--server.address=0.0.0.0"]