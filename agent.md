# SQLite 混合检索问答 Agent (小而美方案)

## 1. 目标

为中小企业提供轻量级知识库问答系统，要求：
- 支持中文/英文文本
- 混合检索：向量相似度 + 关键词全文搜索
- 支持跨模态加权（数字/专有名词）
- 返回 Top-N 精排结果并标注来源
- 可商业使用 OSS + OpenAI Embeddings / LangChain OpenAI 模型
- 简单部署，通过 Docker Compose 启动

---

## 2. 技术选型（固定组件）

| 功能 | 工具 / 模型 | 说明 | OSS 商业许可 |
|------|------------|------|--------------|
| 文本 embedding | OpenAIEmbeddings | 生成向量用于 VSS 检索 | 可商用 |
| 关键词提取 | KeyBERT | 从问题提取关键词，用于 FTS5 检索 | MIT/Apache 2.0，可商用 |
| 精排 / LTR | LightGBM Ranker | 对候选集做混合排序 | MIT，可商用 |
| 跨模态加权 | spaCy | 提取数字和专有名词，命中增加权重 | MIT，可商用 |
| 最终回答生成 | openai (LangChain OpenAI 接口) | 根据 Top-N snippet 生成自然语言回答 | OpenAI 商业许可 |
| 数据存储与检索 | SQLite (FTS5 + VSS) | 向量检索 + 全文检索 | Public Domain / MIT，可商用 |

---

## 3. 混合检索问答流程

1. **用户问题输入**
   - Streamlit 页面获取问题文本

2. **问题分析**
   - **KeyBERT** 提取关键词 → FTS5 全文检索
   - **OpenAIEmbeddings** 生成 query embedding → VSS 向量检索

3. **候选检索**
   - FTS5 返回匹配片段 + BM25 分数 + snippet
   - VSS 返回 Top-K 文档 + embedding 分数

4. **跨模态加权**
   - 使用 **spaCy** 提取问题中的数字和专有名词
   - 文档命中相应 token → 增加权重

5. **候选合并与混合排序**
   - 对 FTS5 和 VSS 结果进行归一化分数
   - 计算混合分数或用 **LightGBM Ranker** 学习排序

6. **Top-N 精排**
   - 选出排序前 10-20 条候选
   - 保留 snippet + 文档来源（文件名）

7. **回答生成**
   - 将 Top-N snippet + 来源信息作为上下文
   - 调用 **LangChain OpenAI** 生成回答
   - 输出中包含回答 + 来源标注

---

## 4. 数据更新与索引管理

1. 将文档放入 `./docs` 目录
2. 初始化 SQLite 数据库：
   - 读取所有文档
   - 生成 embedding → 插入 VSS
   - 建立 FTS5 索引
3. 支持热加载：
   - 文档更新 → 重新 build SQLite 索引 → Streamlit 重载检索器即可

---

## 5. Docker Compose 部署

### 目录结构
```
project/
├─ docker-compose.yml
├─ Dockerfile
├─ unittest/ ## 为单个模块生成独立的单元测试，并确定能跑通
├─ lib/ ## 尽可能将自模块独立到这里，并增加单元测试
├─ tool/load_docs_to_sqlite_vss_fts5.py ## 
├─ app/
│  └─ main.py (Streamlit 问答界面)
├─ docs/ (映射文档目录)
└─ sqlite_db/ (SQLite 文件)

```
### docker-compose.yml 示例

```yaml
version: "3.9"

services:
  
  agent:
    build: .
    container_name: sqlite_rag_agent
    ports:
      - "8501:8501"   # Streamlit 默认端口
    volumes:
      - ./docs:/app/docs
      - ./sqlite_db:/app/sqlite_db
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
```
### Dockerfile 示例
```
FROM python:3.11-slim

WORKDIR /knowledge_base_bot
...
RUN pip install --no-cache-dir -r requirements.txt

EXPOSE 8501

CMD ["streamlit", "run", "app/main.py", "--server.port=8501", "--server.address=0.0.0.0"]
```
### requirements.txt 示例
```
streamlit
langchain
openai
sqlite3
vss
sentence-transformers
keybert
spacy
lightgbm
etc . for unit-testing
```

### 6. 使用方式
	1.	将文档放入 ./docs
	2.	配置 OPENAI_API_KEY 系统变量
    3.  `docker-compose build`
    4.  `docker-compose exec python tool/load_docs_to_sqlite_vss_fts5.py`
	5.	执行：
```
docker-compose up
```
### 7. 优势
	•	小而美：单机 SQLite + Python 即可完成
	•	混合检索：向量相似度 + 关键词全文
	•	跨模态加权：数字 / 专有名词增强相关性
	•	Top-N 精排 + 来源标注：提高回答可解释性
	•	可商业使用：所有 OSS 组件许可清晰，OpenAI Embeddings/LLM 可合法商业调用
	•	低运维成本：Docker Compose 一键启动

⸻

### 8. 注意事项
	•	数据量中小（10万~500万条），SQLite 单机性能良好
	•	LLM 调用需注意 API 限额和成本
	•	snippet 高亮长度和数量可根据页面显示端调整

