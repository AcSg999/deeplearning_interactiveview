# NN Lab / 神经网络实验室

Hi there! NN Lab is a hands-on learning lab where you can explore neural networks through interactive lessons and experiments.

Learn the ideas behind neural networks step by step, adjust model settings, and see how your changes affect learning. Whether you're just getting started or looking to strengthen your understanding, NN Lab helps make deep learning concepts easier to explore.

浏览器只有一个页面。结构和数值动画可离线打开。手写区是 VS Code 风格编辑器加 Notebook 式的运行与输出；打开 localhost 版本后，不用切换到另一个编辑器或终端。

## 运行（Windows PowerShell）

在仓库目录执行：

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python serve.py
```

如果已装 PyTorch，跳过第一条；也可双击 Windows 的 `Start-NNlab.cmd` 启动并自动打开网页。打开 `http://127.0.0.1:8765/`，选择 MLP、CNN、ResNet、DenseNet 或 RNN → 手写 PyTorch。按 **Shift+Enter** 运行公开样例；点 **检查** 进一步验证批量输出和梯度。控制台显示实际 PyTorch CPU 输出。Ctrl+C 停服务。

直接双击 `index.html` 仍能看教材、用数值实验和写代码；浏览器不会把离线计算或格式检查冒充 PyTorch 后端。编辑草稿保存在当前浏览器本地。

## 执行边界

MLP、CNN、ResNet、DenseNet 和 RNN 有可运行的手写单元；每次运行都从固定权重重建模型，不继承上一次的张量或优化器状态。CNN 练习使用 3×3 卷积、ReLU、空间平均和三类读出，检查两种空间尺寸与输入、权重梯度。ResNet 练习实现恒等捷径，使用实际 Conv2d、BatchNorm2d、ReLU 与同形状相加；BN 使用固定统计量，便于复验梯度。DenseNet 练习使用两次 1×1 卷积和通道拼接，保留原始输入并把通道从 2 扩到 4；检查两种空间尺寸的完整输出、输入梯度和卷积核梯度。RNN 练习堆叠两个独立的双向层，保留所有时间位逐位读出；检查两种序列长度及两层双向梯度。后端仅将各课支持的有限 PyTorch 调用解析为受限操作，再交给真实 PyTorch。不是通用的 Jupyter 内核，不执行任意 Python，也不开放公网。测试跑在后端，练习页不默认展示参考解。导出的 `mlp.py`、`cnn.py`、`resnet.py` 、`densenet.py` 或 `rnn.py` 是自己写的模型定义。各线路的结构示例仍只读，不会写进编辑器。

运行测试：`python -m unittest -v test_runner.py`。

MLP、CNN、ResNet 与 DenseNet 的「提示」都可以断网使用。只有在描述为空或只问当前报错、且代码仍与刚运行的版本完全一致时，才会参考本地检查器标记的错误类型。编辑后即清除报错依据，提示不会插入代码。
