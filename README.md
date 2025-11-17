# RAG Document Q&A with Groq and Llama 3

هذا المشروع يوضح كيفية بناء تطبيق Retrieval-Augmented Generation (RAG) بسيط باستخدام Streamlit، LangChain، ومحرك Groq فائق السرعة لتوليد إجابات دقيقة بناءً على مستندات PDF.

## 🚀 الميزات الرئيسية

- **محرك Groq:** يستخدم نموذج `llama-3.1-8b-instant` لزمن استجابة فوري.
- **تضمين HuggingFace:** يستخدم نموذج `all-MiniLM-L6-v2` لتضمين المتجهات.
- **قاعدة بيانات FAISS:** لتخزين المتجهات والبحث السريع عن المستندات.
- **LCEL (LangChain Expression Language):** لتجميع سلسلة RAG بشكل مرن وآمن.

## 🛠️ الإعداد والتشغيل

### المتطلبات الأساسية

يجب أن يكون لديك Python (موصى به 3.10 أو 3.11) مثبتًا على جهازك.

### الخطوة 1: إنشاء البيئة

```bash
conda create -n rag_env python=3.10 -y
conda activate rag_env