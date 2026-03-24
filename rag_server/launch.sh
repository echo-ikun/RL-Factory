#!/bin/bash

set -euo pipefail

#tmux new -s rag_server
#conda activate searchr1
#bash retrieval_launch.sh
#tmux detach
#bash train_ppo.sh

if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    export CUDA_VISIBLE_DEVICES="${RAG_CUDA_VISIBLE_DEVICES:-7}"
fi

export RAG_FAISS_GPU="${RAG_FAISS_GPU:-0}"
export NO_PROXY="${NO_PROXY:-127.0.0.1,localhost}"
export no_proxy="${no_proxy:-127.0.0.1,localhost}"

if command -v nvcc >/dev/null 2>&1; then
    nvcc --version
else
    echo "nvcc not found in PATH, continuing without it"
fi

file_path=/data/zyk_data/agentic_rl/RL-Factory/data/rag_data
index_file=$file_path/e5_Flat.index
corpus_file=$file_path/wiki-18.jsonl
retriever=/data/zyk_data/models/hub/models--intfloat--e5-base-v2/snapshots/f52bf8ec8c7124536f0efb74aca902b2995e5bcd
rag_topk=${RAG_TOPK:-3}

echo "Launching RAG server on CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} (RAG_FAISS_GPU=${RAG_FAISS_GPU})"

python3 rag_server/retrieval_server.py --index_path $index_file \
                                            --corpus_path $corpus_file \
                                            --topk $rag_topk \
                                            --retriever_model $retriever
                                            #&
#sleep 1200
