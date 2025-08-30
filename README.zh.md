# SQLite 混合检索问答 Agent

本项目提供了一个轻量级但功能强大的问答（Q&A）系统，该系统基于 SQLite 数据库实现了混合检索。它被设计为一套适用于中小型企业知识库的“小而美”解决方案。

该系统结合了向量相似度搜索（VSS）和基于关键词的全文搜索（FTS5）来检索相关的文档片段，对其进行重新排序，然后利用大语言模型（LLM）生成带有来源标注的自然语言回答。

## ✨ 功能特性

- **混合检索**: 结合了语义搜索（通过 OpenAI Embeddings）和关键词搜索（SQLite FTS5），以实现稳健而准确的检索。
- **跨模态加权**: 利用 spaCy 识别查询中的特定数字或专有名词，并提升包含这些词语的文档的相关性分数。
- **重新排序**: 使用倒数排序融合（Reciprocal Rank Fusion, RRF）算法合并和排序来自两种检索方法的候选结果。
- **来源标注**: 最终答案明确引用其所依据的源文档，增强了可解释性。
- **商业可行**: 完全基于具有商业友好许可证（MIT, Apache 2.0）的开源软件和 OpenAI 的商业 API 构建。
- **部署简单**: 使用 Docker Compose 可轻松部署为单个容器。
- **高效可扩展**: 充分利用 SQLite 及其 VSS 和 FTS5 扩展的强大功能，适用于在单机上处理 10 万至 500 万条记录的知识库。

## ⚙️ 技术栈

| 组件              | 工具 / 库                                            | 许可证               |
| ---------------------- | ---------------------------------------------------- | -------------------- |
| **Web UI**             | Streamlit                                            | Apache 2.0           |
| **编排**               | LangChain                                            | MIT                  |
| **LLM 与嵌入**         | OpenAI (GPT-4o, text-embedding-3-small)              | 商业许可             |
| **数据库与搜索**       | SQLite (集成 `vss` 和 `fts5` 扩展)                   | 公共领域 / MIT       |
| **关键词提取**         | KeyBERT                                              | MIT                  |
| **用于加权的命名实体识别** | spaCy                                                | MIT                  |
| **部署**               | Docker                                               | Apache 2.0           |

## 🚀 快速开始

### 先决条件

- Docker 和 Docker Compose
- 一个 OpenAI API 密钥

### 1. 克隆仓库

```bash
git clone <repository-url>
cd sqlite_hybrid_search_agent
```

### 2. 配置环境

复制环境文件示例，并填入您的 OpenAI API 密钥。

```bash
cp .env.example .env
```

然后，编辑 `.env` 文件并插入您的密钥：

```
OPENAI_API_KEY="sk-..."
```

### 3. 添加您的文档

将您的文本文档（`.txt`, `.md`）放入 `./docs` 目录。项目已包含一个示例文档。

### 4. 构建并运行服务

首次运行时，Docker 将构建镜像，这包括下载所有 Python 包和 spaCy 模型。

```bash
docker-compose up --build
```

Web 应用将在 `http://localhost:8501` 上可用。

### 5. 将数据加载到 SQLite

在提问之前，您需要处理您的文档并将其加载到 SQLite 数据库中。

打开一个 **新的终端** 并运行以下命令：

```bash
docker-compose exec agent python tool/load_docs_to_sqlite_vec_fts5.py
```

该脚本将：
1. 从 `./docs` 文件夹中读取所有文档。
2. 使用 OpenAI API 为每个文档块生成嵌入向量。
3. 创建并填充 SQLite 数据库（`knowledge_base.db`），包含内容、FTS 索引和向量嵌入。

### 6. 开始提问！

刷新 Streamlit Web 页面。现在您可以就文档内容进行提问了。

## 📁 项目结构

```
/
├── app/
│   └── main.py             # Streamlit Web 应用
├── lib/
│   ├── config.py           # 集中化配置
│   └── retriever.py        # 核心混合检索与问答逻辑
├── tool/
│   └── load_docs_to_sqlite_vss_fts5.py # 数据注入脚本
├── unittest/
│   └── test_retriever.py   # retriever 的单元测试
├── docs/                   # 在此放置您的文档
├── sqlite_db/              # 存储生成的 SQLite 数据库
├── .env.example            # 环境变量模板
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.zh.md
```

## ⚖️ 许可证

本项目采用 MIT 许可证。详情请见 `LICENSE` 文件。
