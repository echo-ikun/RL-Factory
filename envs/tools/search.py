import os

import requests
from mcp.server.fastmcp import FastMCP  # 假设您已有这个基础库


RAG_SERVICE_URL = os.environ.get("RAG_SERVICE_URL", "http://127.0.0.1:5003/retrieve")
RAG_REQUEST_TIMEOUT = float(os.environ.get("RAG_REQUEST_TIMEOUT", "10"))

mcp = FastMCP("LocalServer")

@mcp.tool()
def query_rag(query: str, topk: int = 3):
    """MCP RAG Query Tool (Synchronous Version)
    
    Args:
        query: query text
        topk: The default number of documents returned is 3
        
    Returns:
        str: The formatted query result
    """
    try:
        session = requests.Session()
        session.trust_env = False

        # 构建请求数据
        request_data = {
            "queries": [query],
            "topk": topk,
            "return_scores": True
        }
        # 设置请求头
        headers = {
            "Content-Type": "application/json"
        }

        response = session.post(
            RAG_SERVICE_URL,
            json=request_data,
            headers=headers,
            timeout=RAG_REQUEST_TIMEOUT
        )
        
        response.raise_for_status()
        
        # 解析响应
        result = response.json()
        
        if not result.get("result"):
            return "⚠️ No relevant documents found"
            
        return result
        
    except requests.exceptions.Timeout:
        return "⚠️ RAG service request timeout, please check if the service is running properly"
    except requests.exceptions.ConnectionError:
        return "⚠️ Unable to connect to RAG service, please ensure that the service is running"
    except requests.exceptions.RequestException as e:
        response = getattr(e, "response", None)
        detail = response.text if response is not None else "No detail"
        return f"⚠️ RAG service request failed: {str(e)}\nDetail: {detail}"
    except Exception as e:
        return f"⚠️ RAG query failed: {str(e)}\nError type: {type(e).__name__}"


if __name__ == "__main__":
    print("\nStart MCP service:")
    mcp.run(transport='stdio')
