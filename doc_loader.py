"""
通用文档加载器
支持：PDF, Word, Excel, TXT
"""

import os
from typing import List
from langchain_core.documents import Document

# PDF
try:
    from langchain_community.document_loaders import PyPDFLoader
except:
    PyPDFLoader = None

try:
    import pdfplumber
except:
    pdfplumber = None

# Word
try:
    from docx import Document as DocxDocument
except:
    DocxDocument = None

# Excel
try:
    import openpyxl
    import pandas as pd
except:
    openpyxl = None
    pd = None


class UniversalDocumentLoader:
    """通用文档加载器 - 支持 PDF/Word/Excel/TXT"""

    @staticmethod
    def load_pdf(filepath: str) -> str:
        """加载 PDF 文件"""
        text_parts = []

        # 方法1：使用 PyPDFLoader
        if PyPDFLoader:
            try:
                loader = PyPDFLoader(filepath)
                pages = loader.load()
                for page in pages:
                    if page.page_content.strip():
                        text_parts.append(page.page_content)
                if text_parts:
                    return "\n".join(text_parts)
            except Exception as e:
                print(f"PyPDFLoader 失败: {e}")

        # 方法2：使用 pdfplumber（更稳定）
        if pdfplumber:
            try:
                with pdfplumber.open(filepath) as pdf:
                    for page in pdf.pages:
                        text = page.extract_text()
                        if text:
                            text_parts.append(text)
                return "\n".join(text_parts)
            except Exception as e:
                print(f"pdfplumber 失败: {e}")

        return ""

    @staticmethod
    def load_word(filepath: str) -> str:
        """加载 Word 文件 (.docx)"""
        if not DocxDocument:
            return "请安装 python-docx: pip install python-docx"

        try:
            doc = DocxDocument(filepath)
            paragraphs = []
            for para in doc.paragraphs:
                if para.text.strip():
                    paragraphs.append(para.text)
            return "\n".join(paragraphs)
        except Exception as e:
            return f"Word 解析失败: {e}"

    @staticmethod
    def load_excel(filepath: str) -> str:
        """加载 Excel 文件"""
        if not pd:
            return "请安装 pandas 和 openpyxl: pip install pandas openpyxl"

        try:
            # 读取所有 sheet
            excel_file = pd.ExcelFile(filepath)
            all_text = []

            for sheet_name in excel_file.sheet_names:
                df = pd.read_excel(filepath, sheet_name=sheet_name)
                all_text.append(f"【工作表: {sheet_name}】")

                # 将表格转换为文本描述
                # 方法1：转为 markdown 表格格式
                all_text.append(df.to_markdown(index=False))

                # 方法2：逐行描述（可选，更自然）
                # for idx, row in df.iterrows():
                #     row_text = "，".join([f"{col}:{row[col]}" for col in df.columns])
                #     all_text.append(row_text)

            return "\n".join(all_text)
        except Exception as e:
            return f"Excel 解析失败: {e}"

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

        print(f"正在加载: {os.path.basename(filepath)}")

        if ext == '.pdf':
            content = UniversalDocumentLoader.load_pdf(filepath)
        elif ext in ['.docx', '.doc']:
            content = UniversalDocumentLoader.load_word(filepath)
        elif ext in ['.xlsx', '.xls']:
            content = UniversalDocumentLoader.load_excel(filepath)
        elif ext == '.txt':
            content = UniversalDocumentLoader.load_txt(filepath)
        else:
            content = f"不支持的文件格式: {ext}"

        return Document(
            page_content=content,
            metadata={"source": os.path.basename(filepath), "type": ext}
        )

    @staticmethod
    def load_directory(docs_dir: str) -> List[Document]:
        """批量加载目录下的所有支持文档"""
        documents = []
        supported_exts = ['.txt', '.pdf', '.docx', '.doc', '.xlsx', '.xls']

        for root, dirs, files in os.walk(docs_dir):
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext in supported_exts:
                    filepath = os.path.join(root, file)
                    try:
                        doc = UniversalDocumentLoader.load_document(filepath)
                        if doc.page_content and len(doc.page_content) > 50:  # 过滤空文档
                            documents.append(doc)
                            print(f"  ✅ 成功加载 ({len(doc.page_content)} 字符)")
                        else:
                            print(f"  ⚠️ 内容为空或太少: {file}")
                    except Exception as e:
                        print(f"  ❌ 失败: {e}")

        print(f"\n📊 共成功加载 {len(documents)} 个文档")
        return documents


# 测试代码
if __name__ == "__main__":
    loader = UniversalDocumentLoader()
    docs = loader.load_directory("./docs")
    for doc in docs:
        print(f"\n📄 {doc.metadata['source']} ({doc.metadata['type']})")
        print(f"   内容预览: {doc.page_content[:100]}...")