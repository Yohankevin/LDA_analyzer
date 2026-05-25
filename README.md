# LDA 主题模型分析软件

这是 Streamlit Cloud 部署版，尽量保持简单，直接部署 `app.py`。

## GitHub 仓库需要上传的文件

```text
app.py
requirements.txt
README.md
.gitignore
```

## Streamlit Cloud 设置

部署时只需要填写：

```text
Main file path: app.py
```

部署成功后，别人访问 Streamlit Cloud 给你的网址即可，不再使用 `localhost:8506`。

## 本地测试

```powershell
cd "G:\谷沅翰\博士学习\Vscode\lda_topic_analyzer_github"
C:\Users\93905\anaconda3\python.exe -m streamlit run app.py --server.port 8506
```

## 说明

为了保证云端能快速打开，本部署版没有强制安装 `pyLDAvis` 和 `gensim`。

- 页面仍然可以正常运行 LDA 主题分析。
- 如果云端没有 `pyLDAvis`，页面会显示备用主题气泡图。
- 如果云端没有 `gensim`，一致性指标可能显示为 `N/A`，不影响主题模型运行。
