"""
多粒度语义分块器 - 集成智能体自评估机制
支持：PDF, Word, Excel, PPTX, TXT 格式
支持：中英文混合文档
"""

import os

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from typing import List, Tuple, Dict
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ==================== 通用文档加载器（内嵌） ====================

class UniversalDocumentLoader:
    """通用文档加载器 - 支持 PDF/Word/Excel/PPTX/TXT"""

    @staticmethod
    def load_pdf(filepath: str) -> str:
        """加载 PDF 文件"""
        text_parts = []

        # 方法1：使用 PyPDFLoader
        try:
            from langchain_community.document_loaders import PyPDFLoader
            loader = PyPDFLoader(filepath)
            pages = loader.load()
            for page in pages:
                if page.page_content.strip():
                    text_parts.append(page.page_content)
            if text_parts:
                return "\n".join(text_parts)
        except Exception:
            pass

        # 方法2：使用 pdfplumber（更稳定）
        try:
            import pdfplumber
            with pdfplumber.open(filepath) as pdf:
                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        text_parts.append(text)
            return "\n".join(text_parts)
        except Exception as e:
            return f"PDF解析失败: {e}"

    @staticmethod
    def load_word(filepath: str) -> str:
        """加载 Word 文件 (.docx)"""
        try:
            from docx import Document as DocxDocument
            doc = DocxDocument(filepath)
            paragraphs = []
            for para in doc.paragraphs:
                if para.text.strip():
                    paragraphs.append(para.text)
            # 也提取表格内容
            for table in doc.tables:
                for row in table.rows:
                    row_text = " | ".join([cell.text for cell in row.cells])
                    if row_text.strip():
                        paragraphs.append(row_text)
            return "\n".join(paragraphs)
        except Exception as e:
            return f"Word解析失败: {e}"

    @staticmethod
    def load_excel(filepath: str) -> str:
        """加载 Excel 文件"""
        try:
            import pandas as pd
            # 读取所有 sheet
            excel_file = pd.ExcelFile(filepath)
            all_text = []

            for sheet_name in excel_file.sheet_names:
                df = pd.read_excel(filepath, sheet_name=sheet_name)
                all_text.append(f"【工作表: {sheet_name}】")
                # 转为表格文本
                all_text.append(df.to_string(index=False))

            return "\n".join(all_text)
        except Exception as e:
            return f"Excel解析失败: {e}"

    @staticmethod
    def load_pptx(filepath: str) -> str:
        """加载 PPTX 文件"""
        try:
            from pptx import Presentation
            prs = Presentation(filepath)
            text_parts = []

            for slide_idx, slide in enumerate(prs.slides):
                slide_text = []
                for shape in slide.shapes:
                    if hasattr(shape, "text") and shape.text.strip():
                        slide_text.append(shape.text)
                # 也提取表格中的文字
                for shape in slide.shapes:
                    if hasattr(shape, "table"):
                        for row in shape.table.rows:
                            for cell in row.cells:
                                if cell.text.strip():
                                    slide_text.append(cell.text)
                if slide_text:
                    text_parts.append(f"【第{slide_idx + 1}页】\n" + "\n".join(slide_text))

            return "\n\n".join(text_parts) if text_parts else "PPTX文件中没有提取到文本内容"
        except Exception as e:
            return f"PPTX解析失败: {e}"

    @staticmethod
    def load_txt(filepath: str) -> str:
        """加载 TXT 文件"""
        encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1']
        for encoding in encodings:
            try:
                with open(filepath, 'r', encoding=encoding) as f:
                    return f.read()
            except UnicodeDecodeError:
                continue
        return "无法读取文件，编码不支持"

    @staticmethod
    def load_document(filepath: str) -> Document:
        """根据文件扩展名自动选择加载器"""
        ext = os.path.splitext(filepath)[1].lower()
        filename = os.path.basename(filepath)

        print(f"  正在加载: {filename}")

        if ext == '.pdf':
            content = UniversalDocumentLoader.load_pdf(filepath)
        elif ext in ['.docx', '.doc']:
            content = UniversalDocumentLoader.load_word(filepath)
        elif ext in ['.xlsx', '.xls']:
            content = UniversalDocumentLoader.load_excel(filepath)
        elif ext == '.pptx':
            content = UniversalDocumentLoader.load_pptx(filepath)
        elif ext == '.txt':
            content = UniversalDocumentLoader.load_txt(filepath)
        else:
            content = f"不支持的文件格式: {ext}"

        # 在内容开头加上文件名，让系统知道文档标题
        enhanced_content = f"【文件名：{filename}】\n\n{content}"

        return Document(
            page_content=enhanced_content,
            metadata={"source": filename, "type": ext}
        )

    @staticmethod
    def load_directory(docs_dir: str) -> List[Document]:
        """批量加载目录下的所有支持文档"""
        documents = []
        supported_exts = ['.txt', '.pdf', '.docx', '.doc', '.xlsx', '.xls', '.pptx']

        if not os.path.exists(docs_dir):
            print(f"❌ 文件夹不存在: {docs_dir}")
            return documents

        print(f"\n📂 扫描文件夹: {docs_dir}")

        for root, dirs, files in os.walk(docs_dir):
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext in supported_exts:
                    filepath = os.path.join(root, file)
                    try:
                        doc = UniversalDocumentLoader.load_document(filepath)
                        if doc.page_content and len(doc.page_content) > 50:
                            documents.append(doc)
                            print(f"    ✅ 成功 ({len(doc.page_content)} 字符)")
                        else:
                            print(f"    ⚠️ 内容过短: {file}")
                    except Exception as e:
                        print(f"    ❌ 失败: {e}")

        print(f"\n📊 共成功加载 {len(documents)} 个文档")
        return documents


# ==================== 智能分块器（带 Agent 自评估） ====================

class SmartChunker:
    """多粒度语义分块器 - 集成智能体自评估机制"""

    def __init__(self):
        """初始化嵌入模型"""
        print("🔧 初始化嵌入模型...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-small-zh-v1.5",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )

        # 定义三种粒度的配置
        self.granularities = {
            "fine": {
                "chunk_size": 300,
                "chunk_overlap": 50,
                "description": "细粒度，适合精确查找具体细节"
            },
            "medium": {
                "chunk_size": 600,
                "chunk_overlap": 100,
                "description": "中粒度，适合大多数问答场景"
            },
            "coarse": {
                "chunk_size": 1000,
                "chunk_overlap": 150,
                "description": "粗粒度，适合总结概括类问题"
            }
        }

        self.vector_stores = {}
        self._current_granularity_idx = 0

    def semantic_split(self, documents: List[Document], chunk_size: int, chunk_overlap: int) -> List[Document]:
        """语义增强的分块"""
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
        )
        chunks = text_splitter.split_documents(documents)

        # 优化：合并过小的块
        optimized = self._merge_small_chunks(chunks, chunk_size)

        return optimized

    def _merge_small_chunks(self, chunks: List[Document], target_size: int) -> List[Document]:
        """合并过小的块，保持语义完整性"""
        if len(chunks) <= 1:
            return chunks

        optimized = []
        buffer = []
        buffer_size = 0

        for chunk in chunks:
            chunk_size = len(chunk.page_content)

            if chunk_size < target_size * 0.3 and buffer_size + chunk_size < target_size:
                buffer.append(chunk)
                buffer_size += chunk_size
            else:
                if buffer:
                    merged_content = "\n".join([c.page_content for c in buffer])
                    merged_chunk = Document(
                        page_content=merged_content,
                        metadata=buffer[0].metadata
                    )
                    optimized.append(merged_chunk)
                    buffer = []
                    buffer_size = 0
                optimized.append(chunk)

        if buffer:
            merged_content = "\n".join([c.page_content for c in buffer])
            merged_chunk = Document(
                page_content=merged_content,
                metadata=buffer[0].metadata
            )
            optimized.append(merged_chunk)

        return optimized

    def build_multi_granularity_index(self, docs_dir: str = "./docs"):
        """构建多粒度索引 - 支持所有格式"""
        print("=" * 60)
        print("🚀 开始构建多粒度语义索引...")
        print("=" * 60)

        loader = UniversalDocumentLoader()
        documents = loader.load_directory(docs_dir)

        if len(documents) == 0:
            print("❌ 没有找到任何支持的文档")
            print("💡 请在 docs 文件夹下放入 .txt, .pdf, .docx, .xlsx, .pptx 文件")
            return False

        total_chars = sum(len(doc.page_content) for doc in documents)
        print(f"\n📈 总字符数: {total_chars:,}")

        for name, config in self.granularities.items():
            print(f"\n{'─' * 50}")
            print(f"📊 正在构建 [{name}] 粒度索引...")
            print(f"   描述: {config['description']}")
            print(f"   参数: chunk_size={config['chunk_size']}, overlap={config['chunk_overlap']}")

            chunks = self.semantic_split(documents, config['chunk_size'], config['chunk_overlap'])
            print(f"   📄 切分为 {len(chunks)} 个文本块")

            vector_store = Chroma.from_documents(
                documents=chunks,
                embedding=self.embeddings,
                persist_directory=f"./chroma_db_{name}"
            )
            self.vector_stores[name] = vector_store

            if chunks:
                preview = chunks[0].page_content[:150].replace('\n', ' ')
                print(f"   📝 样例: {preview}...")

        print("\n" + "=" * 60)
        print("✅ 多粒度索引构建完成！")
        print(f"   可用粒度: {', '.join(self.vector_stores.keys())}")
        print("=" * 60)
        return True

    def load_existing_indexes(self):
        """加载已存在的索引"""
        print("🔍 检查已存在的索引...")

        for name in self.granularities.keys():
            index_path = f"./chroma_db_{name}"
            if os.path.exists(index_path):
                try:
                    vector_store = Chroma(
                        persist_directory=index_path,
                        embedding_function=self.embeddings
                    )
                    self.vector_stores[name] = vector_store
                    print(f"   ✅ 加载索引: {name}")
                except Exception as e:
                    print(f"   ⚠️ 加载失败 {name}: {e}")

        if self.vector_stores:
            print(f"📊 已加载 {len(self.vector_stores)} 个粒度索引")
            return True
        else:
            print("   ⚠️ 未找到任何索引，需要重新构建")
            return False

    def analyze_question_type(self, question: str) -> str:
        """分析问题类型"""
        question_lower = question.lower()

        summary_keywords = ["概括", "总结", "介绍了", "讲述了", "主要内容", "是什么", "有哪些", "列出", "全部", "几篇",
                            "多少", "文件名", "文档名"]
        for kw in summary_keywords:
            if kw in question_lower:
                return "summary"

        detail_keywords = ["具体", "详细", "多少", "什么时候", "哪里", "谁", "为什么", "怎么", "哪个"]
        for kw in detail_keywords:
            if kw in question_lower:
                return "detail"

        if len(question) < 10:
            return "concept"

        return "general"

    def select_granularity(self, question_type: str) -> str:
        """根据问题类型选择粒度"""
        mapping = {
            "summary": "coarse",
            "concept": "coarse",
            "detail": "fine",
            "general": "medium"
        }
        return mapping.get(question_type, "medium")

    def adaptive_retrieve(self, question: str, k: int = 5) -> Tuple[str, List[Document]]:
        """自适应检索"""
        q_type = self.analyze_question_type(question)
        print(f"🔍 问题分析: {q_type}")

        granularity = self.select_granularity(q_type)
        print(f"📚 选择粒度: {granularity} ({self.granularities[granularity]['description']})")

        vector_store = self.vector_stores.get(granularity)
        if not vector_store:
            for name, store in self.vector_stores.items():
                vector_store = store
                granularity = name
                break

        if not vector_store:
            return "none", []

        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k}
        )
        docs = retriever.invoke(question)

        return granularity, docs

    def fallback_retrieve(self, question: str, k: int = 5) -> Tuple[str, List[Document]]:
        """降级检索"""
        print("⚠️ 降级检索：尝试所有粒度...")

        best_docs = []
        best_granularity = "medium"

        for name, vector_store in self.vector_stores.items():
            retriever = vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": k}
            )
            docs = retriever.invoke(question)
            if len(docs) > len(best_docs):
                best_docs = docs
                best_granularity = name

        return best_granularity, best_docs

    def _call_llm(self, question: str, docs: List[Document], llm_client) -> str:
        """调用大模型生成答案"""
        if not docs:
            return "未找到相关文档内容"

        # 构建上下文
        context_parts = []
        for doc in docs[:5]:
            content = doc.page_content
            if isinstance(content, bytes):
                content = content.decode('utf-8', errors='replace')
            context_parts.append(content)

        context = "\n\n---\n\n".join(context_parts)

        # 使用列表构建 prompt
        prompt_lines = [
            "请根据以下【参考文档】回答问题。",
            "",
            "【参考文档】",
            context,
            "",
            "【问题】",
            question,
            "",
            "【要求】",
            "1. 必须基于参考文档回答",
            "2. 如果文档中没有相关信息，请明确说'文档中没有提到'",
            "3. 回答要具体、完整",
            "4. 如果文档中有具体数字（如篇数、数量），请准确引用",
            "5. 如果问有哪些文档或文件名，请从【参考文档】中查找【文件名：xxx】的标记",
            "",
            "【回答】"
        ]
        prompt = "\n".join(prompt_lines)

        try:
            response = llm_client.chat.completions.create(
                model="deepseek-chat",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=2000
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"调用大模型失败: {e}"

    def _is_answer_satisfactory(self, question: str, answer: str, llm_client) -> bool:
        """用大模型评估答案质量（智能体自评估）"""
        if not answer or len(answer) < 10:
            return False

        eval_prompt = f"""请判断以下【回答】是否充分回答了【问题】。

【问题】
{question}

【回答】
{answer}

【判断标准】
- 充分：回答直接回答了问题，提供了具体信息，没有说"不知道"、"未找到"
- 不充分：回答含糊、太短、说"未找到"、"没有提到"、或者完全答非所问

只输出一个词：充分 或 不充分

【输出】"""

        try:
            response = llm_client.chat.completions.create(
                model="deepseek-chat",
                messages=[{"role": "user", "content": eval_prompt}],
                temperature=0,
                max_tokens=10
            )
            result = response.choices[0].message.content.strip()
            return "充分" in result
        except Exception as e:
            # 降级：用规则判断
            print(f"⚠️ 评估失败，降级为规则判断: {e}")
            unsatisfied = ["未找到", "没有提到", "文档中没有", "无法回答", "没有相关信息"]
            for kw in unsatisfied:
                if kw in answer:
                    return False
            return len(answer) > 30

    def _switch_granularity(self):
        """切换当前使用的粒度"""
        granularities = list(self.vector_stores.keys())
        if granularities:
            self._current_granularity_idx = (self._current_granularity_idx + 1) % len(granularities)
            print(f"   切换到: {granularities[self._current_granularity_idx]}")

    # ========== 智能体重试机制 ==========

    def _agent_retry(self, question: str, first_answer: str, first_docs: List[Document], llm_client,
                     k: int = 5) -> Dict:
        """
        智能体重试：当第一次回答质量不佳时，自动采取行动改进
        """
        print("🤖 智能体介入：检测到回答质量不佳，启动重试机制...")

        # 分析第一次回答的问题
        if "未找到" in first_answer or "没有提到" in first_answer:
            # 策略1：改写问题，扩大检索范围
            print("   策略1: 改写问题，扩大检索范围")
            rewritten_question = f"请详细说明关于「{question}」的所有相关信息"
            granularity, docs = self.adaptive_retrieve(rewritten_question, k * 2)

        elif len(first_answer) < 50:
            # 策略2：切换到更粗的粒度获取更多上下文
            print("   策略2: 切换到粗粒度获取更多上下文")
            vector_store = self.vector_stores.get("coarse")
            if vector_store:
                retriever = vector_store.as_retriever(search_kwargs={"k": k * 2})
                docs = retriever.invoke(question)
                granularity = "coarse"
            else:
                granularity, docs = self.adaptive_retrieve(question, k * 2)
        else:
            # 策略3：保留原结果
            print("   策略3: 答案质量尚可，保留原结果")
            return {
                "answer": first_answer,
                "granularity_used": "original",
                "source_documents": first_docs,
                "agent_triggered": False
            }

        # 重新生成答案
        new_answer = self._call_llm(question, docs, llm_client)

        print(f"   原回答长度: {len(first_answer)} 字符")
        print(f"   新回答长度: {len(new_answer)} 字符")
        print("✅ 智能体重试完成")

        return {
            "answer": new_answer,
            "granularity_used": granularity,
            "source_documents": docs,
            "agent_triggered": True,
            "original_answer": first_answer
        }

    def smart_qa(self, question: str, llm_client, k: int = 5, max_retries: int = 2, enable_agent: bool = True) -> Dict:
        """
        智能问答：带智能体重试机制的RAG

        参数:
            question: 用户问题
            llm_client: DeepSeek API 客户端
            k: 检索文档数量
            max_retries: 最大重试次数
            enable_agent: 是否启用智能体重试（默认启用）
        """
        results = {
            "answer": None,
            "granularity_used": None,
            "retry_count": 0,
            "source_documents": [],
            "agent_triggered": False
        }

        for attempt in range(max_retries):
            # 自适应检索
            granularity, docs = self.adaptive_retrieve(question, k)
            results["granularity_used"] = granularity
            results["source_documents"] = docs

            # 如果没有检索到文档，扩大检索范围
            if len(docs) == 0 and attempt < max_retries - 1:
                print(f"🔄 未检索到文档，扩大检索范围 (尝试 {attempt + 2}/{max_retries})")
                k = k * 2
                continue

            # 构建prompt并调用LLM
            answer = self._call_llm(question, docs, llm_client)
            results["answer"] = answer
            results["retry_count"] = attempt

            # 用大模型评估答案质量
            is_satisfactory = self._is_answer_satisfactory(question, answer, llm_client)

            if is_satisfactory:
                print(f"✅ 答案质量合格，使用 {granularity} 粒度")
                break
            elif attempt < max_retries - 1 and enable_agent:
                # 启用智能体重试
                print(f"🔄 答案质量不佳，启动智能体重试 (尝试 {attempt + 2}/{max_retries})")
                agent_result = self._agent_retry(question, answer, docs, llm_client, k)
                results["answer"] = agent_result["answer"]
                results["granularity_used"] = agent_result["granularity_used"]
                results["source_documents"] = agent_result["source_documents"]
                results["agent_triggered"] = agent_result.get("agent_triggered", True)
                results["retry_count"] = attempt + 1
                break
            elif attempt < max_retries - 1:
                # 普通重试：切换粒度
                print(f"🔄 答案质量不佳，切换到其他粒度重试 (尝试 {attempt + 2}/{max_retries})")
                self._switch_granularity()

        return results


# ==================== 测试代码 ====================

if __name__ == "__main__":
    print("=" * 60)
    print("SmartChunker 测试（带智能体自评估）")
    print("=" * 60)

    chunker = SmartChunker()

    if not chunker.load_existing_indexes():
        chunker.build_multi_granularity_index("./docs")

    print("\n🎉 SmartChunker 初始化完成！")
    print("智能体自评估机制已启用")
    print("文件名自动注入功能已启用")
    print("支持格式: TXT, PDF, DOCX, XLSX, PPTX")