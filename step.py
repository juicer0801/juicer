import numpy as np
import weakref                          # 弱引用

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
        self.generation = 0

    def set_creator(self, func):             # 设置函数
        self.creator = func
        self.generation = func.generation + 1


    def cleargrad(self):
        self.grad = None

    def backward(self):

        # 判断梯度, 如果没有梯度则设置为全1的数组
        if self.grad is None:
            self.grad = np.ones_like(self.data)                 # 反向传播

        # 生成函数列表
        funcs = []
        # 生成已seen_set
        seen_set = set()

        # 添加函数的函数，按照generation排序，以便逆序传播
        def add_func(f):
            if f not in seen_set:
                funcs.append(f)
                seen_set.add(f)
                funcs.sort(key=lambda x: x.generation)

        # 添加函数
        add_func(self.creator)

        # 逆序传播
        while funcs:
            # 从列表中取出函数
            f = funcs.pop()
            # 处将输出变量 outputs 的导数汇总在列表outputs中
            gys = [output.grad for output in f.outputs]

            # 反向传播
            gxs = f.backward(*gys)

            # 如果输入不是元组则转换为元组
            if not isinstance(gxs, tuple):
                gxs = (gxs,)

            # 将输入变量 inputs 的导数汇总在列表inputs中
            for x, gx in zip(f.inputs, gxs):
                if x.grad is None:
                    x.grad = gx
                else:
                    x.grad = x.grad + gx

                # 如果有函数则添加到列表中
                if x.creator is not None:
                    add_func(x.creator)


# 数组转换函数, 如果是标量则转换为数组
def as_array(x):
    # 判断是否为标量
    if np.isscalar(x):
        return np.array(x)
    return x


# 函数基类
class Function:
    def __call__(self, *inputs):
        # 从输入中获取数据
        xs = [x.data for x in inputs]
        # 前向传播  xs是一个存储输入数据的列表
        ys = self.forward(*xs)
        # 如果 ys 不是元组则转换为元组
        if not isinstance(ys, tuple):
            ys = (ys,)
        # 将数据包装为变量
        outputs = [Variable(as_array(y)) for y in ys]

        # 按照generation排序输出（取出最大的generation）
        self.generation = max([x.generation for x in inputs])

        # 设置创建函数关系
        for output in outputs:
            output.set_creator(self)

        # 保存输入和输出
        self.inputs = inputs

        # 保存输出（使用弱引用）
        self.outputs = [weakref.ref(output) for output in outputs]

        # 返回输出
        return outputs if len(outputs) > 1 else outputs[0]

    def forward(self, xs):
        raise NotImplementedError()

    def backward(self, gys):
        raise NotImplementedError()

class Square(Function):
    def forward(self, x):
        y = x ** 2
        return y

    def backward(self, gy):
        x = self.inputs[0].data
        gx = 2 * x * gy
        return gx


def square(x):
    return Square()(x)


class Add(Function):
    def forward(self, x0, x1):
        y = x0 + x1
        return y

    def backward(self, gy):
        return gy, gy


def add(x0, x1):
    return Add()(x0, x1)


# 测试
x0 = Variable(np.array(2))
x1 = Variable(np.array(3))
y = add(x0, x1)
print(y.data)
