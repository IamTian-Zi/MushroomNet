MushroomNet 1.0.0rc2 ｜ 首批体验指南

用一组特征或图像训练联想记忆，随后识别熟悉的输入。安装只需要标准 Windows x64
CPython 3.10～3.14 和 NumPy。无需安装编译器、PyTorch 或 CUDA。没有 NumPy 时
pip 会联网下载。建议让 pip 自动选择兼容的新版 NumPy。

一、安装

保留原始 ZIP。在它所在的文件夹打开 PowerShell。已使用虚拟环境时只执行这一行。

python -m pip install .\MushroomNet-1.0.0rc2.zip

希望独立体验时，改用下面三行创建专用环境，无需激活。

python -m venv .venv-mn
.\.venv-mn\Scripts\python.exe -m pip install .\MushroomNet-1.0.0rc2.zip
.\.venv-mn\Scripts\python.exe -m mushroomnet.visual_homing --output .\mn-demo

后续命令中的 python 都代表安装了 MushroomNet 的解释器。若创建了专用环境，
用 .\.venv-mn\Scripts\python.exe 代替 python。解压后也可在本文件所在目录
执行 python -m pip install . 安装。这个 ZIP 仅供本地安装，不需要在 PyPI 搜索。

二、看一次学习和归巢

python -c "import mushroomnet as mn; print(mn.__version__)"
python -m mushroomnet.visual_homing --output .\mn-demo

第一行应显示 1.0.0rc2。第二行在当前目录生成 mn-demo 文件夹。
双击 mn-demo\report.html 查看训练前后的归巢轨迹。本版参考结果为训练后
24/24 到达，未训练时 0/24。重复运行会覆盖同名报告文件，可换一个输出目录。

三、在自己的代码里使用

解压后在本文件所在目录运行 python examples\quickstart.py，预期输出 [0, 1, 0, 1]。
该示例还会检查模型保存、加载后预测是否一致。打开 examples\quickstart.py，
将 x 换成自己的浮点特征矩阵，将 y 换成从 0 开始的整数类别，设置 input_dim
为每行特征数、output_dim 为类别数。示例仅检查训练样本回忆，不代表泛化准确率。
图像批处理、持续学习与 PyTorch 用法见 docs\API.md。

四、遇到问题

运行以下两行检查 Python 版本和安装位置。

python -c "import platform,sys; print(platform.platform(), sys.version)"
python -m pip show mushroomnet numpy

此包不支持 Windows ARM 原生解释器、32 位、自由线程版或其他操作系统。
若提示找不到文件，请检查当前目录和 ZIP 文件名是否一致。若能安装但无法导入，
请确认编辑器选择的解释器与安装时一致。反馈时请附系统、Python 和 NumPy 版本、
运行命令、期望和实际结果，移除个人路径和私有数据。

如需卸载，在相同环境执行 python -m pip uninstall mushroomnet。
