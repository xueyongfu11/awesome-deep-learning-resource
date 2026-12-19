[TOC]


# llm-model-acceleration

- [AIInfraGuide](https://github.com/caomaolufei/AIInfraGuide)
- [Awesome-ML-SYS-Tutorial](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial)

- flashMLA

  - 个人注释版：https://github.com/xueyongfu11/FlashMLA
  - CUDA C代码分析

    - [FlashMLA源码解析](https://zhuanlan.zhihu.com/p/27722399792)
    - [深度解析FlashMLA: 一文读懂大模型加速新利器](https://zhuanlan.zhihu.com/p/27976368445)
    - [flashMLA 深度解析](https://zhuanlan.zhihu.com/p/26080342823)
  - Triton代码分析

    - [FlashMLA 源码分析](https://zhuanlan.zhihu.com/p/27257803590)
- flash-attention

  - https://github.com/Dao-AILab/flash-attention
  - 原理介绍：[FlashAttention V1 学习笔记](https://blog.csdn.net/weixin_43378396/article/details/137635161)
  - [flash attention triton视频视频讲解](https://www.bilibili.com/video/BV1j59tY1EFt)：[my code](https://github.com/xueyongfu11/flash-attention/blob/main/flash_attn/flash_attn_triton.py)
- ring attention

  - [ring attention + flash attention：超长上下文之路](https://zhuanlan.zhihu.com/p/683714620)
- [Multi Query Attention和Group-Query Attention介绍](https://mp.weixin.qq.com/s/wOyDpxcxKATxGrP8W-1w2Q)
- Efficient Streaming Language Models with Attention Sinks
- [Transformer参数量、计算量、显存占用分析](https://mp.weixin.qq.com/s/4_6J7-NZML5pTGTSH1-KMg)
- SELF-ATTENTION DOES NOT NEED O(n2) MEMORY

  - 将self-attention的内存占用优化到了O(logn)
  - 考虑一个query和长度为n的key、value列表。attention的计算可以表示为分子和分母的迭代计算，而不需要保存中间计算结果，即i=i+1
  - 传统attention的计算会减去一个最大值防止溢出，新的懒计算的方法无法使用该方法。维护一个当前时刻的最大值，来更新计算结果
  - ![](../assets/xFormer.png)



# 推理框架

- https://github.com/hpcaitech/ColossalAI
- https://github.com/alibaba/rtp-llm
- https://github.com/bentoml/OpenLLM
  - 支持multi-lora, 本质是peft的api调用
- https://github.com/huggingface/text-generation-inference
- DeepSpeed-FastGen
  - https://github.com/microsoft/DeepSpeed/tree/master/blogs/deepspeed-fastgen
- Deepspeed Inference
  - https://www.deepspeed.ai/tutorials/inference-tutorial/
- https://github.com/ModelTC/lightllm
- https://github.com/NVIDIA/FasterTransformer
- https://github.com/NVIDIA/TensorRT-LLM
- https://github.com/Jittor/JittorLLMs
- https://github.com/InternLM/lmdeploy/



# Megatron框架

- [大模型训练之：张量模型并行(TP)，Megatron-LM](https://zhuanlan.zhihu.com/p/622212228)
- [大模型训练之：Megatron源码解读2，模型并行](https://zhuanlan.zhihu.com/p/634377071)


# DeepSeep

- [大模型训练-并行策略](https://mp.weixin.qq.com/s/opALgF1G9d-Lp-AjxhzUVw)

- [Deepspeed的基本使用](https://zhuanlan.zhihu.com/p/650824387)

- deepspeed：https://www.deepspeed.ai/tutorials/pipeline/
  - 推荐使用pytorch Sequential来编排模型
  - 对于forward的多参数输入的情况，将多参数转化为元组，forward只输入一个元组
    类型的参数
  - 在pipline并行中前向和后向是交叉的，因此不能使用分开的前向、后向、step等，
    deepspeed提供了train_batch()
  - LayerSpec可以极大的节约内存占用
  - 使用TiedLayerSpec可以通过指定key来公用同一层的参数
  - demo
    - https://github.com/HuangLK/transpeeder
    - https://github.com/CoinCheung/gdGPT
    - https://github.com/liucongg/ChatGLM-Finetuning



# Blog

- [vLLM Agentic 推理｜面向 Agent 负载的推理优化](https://zhuanlan.zhihu.com/p/2100256469585340391)
- [GLM5.2 大规模模型集群推理实践](https://mp.weixin.qq.com/s/94rkptUsAvq2dXTyI92oEg)
- [大模型部署的方案](https://mp.weixin.qq.com/s/hSFuULV-7bykz-zRmG5CXA)
- [大语言模型推理性能优化汇总](https://mp.weixin.qq.com/s/9mfx5ePcWYvWogeOMPTnqA)
- [推理部署工程师面试题库](https://zhuanlan.zhihu.com/p/673046520)
- [triton中文站](https://triton.hyper.ai/)



## 大模型加速

- [FP8 Attention 中的精度优化：逆序计算与缩放因子选择](https://zhuanlan.zhihu.com/p/2038747362596737621)
- [全栈Transformer推理优化第二季：部署长上下文模型-翻译](https://zhuanlan.zhihu.com/p/697244539)
- [大模型推理妙招—投机采样（Speculative Decoding）](https://zhuanlan.zhihu.com/p/651359908)



## 大模型并行训练

- [如何估算训练一个大语言模型（LLM）所需的 GPU 数量](https://mp.weixin.qq.com/s/2YE_nwSGSty5ewrRsVwhcw)
- [大模型训练之：数据并行上篇(DP, DDP与ZeRO)](https://zhuanlan.zhihu.com/p/617133971)
- [大模型训练之：数据并行下篇( DeepSpeed ZeRO，零冗余优化)](https://zhuanlan.zhihu.com/p/618865052)



## RTP-LLM

- [大模型推理优化实践：KV cache复用与投机采样](https://zhuanlan.zhihu.com/p/697801604)

  - 基于阿里RTP-LLM推理引擎的应用实践
  - 流量达到同一个实例
  - 使用投机采样技术
- [大模型推理框架RTP-LLM对LoRA的支持](https://zhuanlan.zhihu.com/p/698331657)
