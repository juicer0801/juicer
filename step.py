import numpy as np

# 变量类
class Variable:
    # 初始化
    def __init__(self, data):
        # 判断数据类型, 只支持numpy数组
        if data is not None:
            if not isinstance(data, np.ndarray):
                raise TypeError('{} is not supported'.format(type(data)))

        # 记录数据
        self.data = data                       # 记录数据
        self.grad = None                       # 记录梯度
        self.creator = None                    # 记录函数

    def set_creator(self, func):             # 设置函数
        self.creator = func


    def backward(self):

        # 判断梯度, 如果没有梯度则设置为全1的数组
        if self.grad is None:
            self.grad = np.ones_like(self.data)                 # 反向传播

        # 生成函数列表
        funcs = [self.creator]

        # 逆序传播
        while funcs:
            # 从列表中取出函数
            f = funcs.pop()
            # 处将输出变量 outputs 的导数汇总在列表outputs中
            gys = [output.grad for output in f.outputs]

            # 反向传播
            gxs = f.backward(*gys)

            # 如果 gxs 不是元组则转换为元组
            if not isinstance(gxs, tuple):
                gxs = (gxs,)

            # 将输入变量 inputs 的导数汇总在列表inputs中
            for x, gx in zip(f.inputs, gxs):
                x.grad = gx

                # 如果有函数则添加到列表中
                if x.creator is not None:
                    funcs.append(x.creator)


# 数组转换函数, 如果是标量则转换为数组
def as_array(x):
    # 判断是否为标量
    if np.isscalar(x):
        return np.array(x)
    return x


# 函数基类
class Function:
    def __call__(self, inputs):
        # 从输入中获取数据
        xs = [x.data for x in inputs]
        ys = self.forward(*xs)
        if not isinstance(ys, tuple):
            ys = (ys,)
        # 将数据包装为变量
        outputs = [Variable(as_array(y)) for y in ys]

        # 设置创建函数关系
        for output in outputs:
            output.set_creator(self)
        self.inputs = inputs
        self.outputs = outputs
        return outputs if len(outputs) > 1 else outputs[0]

    def forward(self, xs):
        raise NotImplementedError()

    def backward(self, gys):
        raise NotImplementedError()

class Add(Function):
    def forward(self, xs):
        x0, x1 = xs
        y = x0 + x1
        return (y,)


def add(x0, x1):
    return Add()(x0, x1)

