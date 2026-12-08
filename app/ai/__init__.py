"""模型预测接进回放页。

    from app.ai import service
    payload = service.predict_round(data, round_idx, csz_path=path)

    # 或者走 HTTP（页面用的就是这几条）
    GET /api/ai/status                  # 模型在不在（不加载权重）
    GET /api/ai/round/<idx>             # 整回合预测（阻塞）
    GET /api/ai/round/<idx>?progress=1  # 同上，边算边推 NDJSON 进度

模块分工
--------
* :mod:`app.ai.models`   写死的两份权重（`PINNED_WEIGHTS`：`<run>.pt` + `<run>.yaml`）并装上 GPU。
  权重里**必须**有 `calibration` 块（T / bias，见 :mod:`training.calibration`），
  否则 `ModelUnavailable` —— 概率只能从校准推理出，不兼容训练直出的旧权重。
* :mod:`app.ai.features` 把会话里已经加载好的 demo dict 变成模型输入（**复用**
  `scripts/training_data` 的特征代码，不另抄一份）
* :mod:`app.ai.cache`    磁盘缓存的路径 / 键 / 版本（轻量：库页面问"还有几场没缓存"
  时不 import 推理栈）
* :mod:`app.ai.service`  推理（spatial 5 个头 + aim 对枪）、对枪窗口、三层缓存、进度
* :mod:`app.ai.stats`    五个 AI 统计指标 + 整场汇总
* :mod:`app.ai.prewarm`  每场的缓存判定 / 入库后排队 / 把一场交给 AI 队列并等待
  （全库批量在 :mod:`app.analysis`：两个页面的「一键分析」共用它）
* :mod:`app.ai.api`      回放页 / 统计页的 Flask 路由

这个 `__init__` **不 import 上面任何一个**：torch / numba / demo_extract 都是
一两秒级的 import，而 `app.server` 启动时不该为它们等。用的时候
`from app.ai import service`（或在路由里 import）。
"""
