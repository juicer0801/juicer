import numpy as np
import weakref                          # 弱引用
import contextlib                       # 上下文管理器

class Config:
    enable_backprop = True

# 上下文管理器（配置类）
@contextlib.contextmanager
def using_config(name, value):
    # 获取旧值
    old_value = getattr(Config, name)
    # 设置新值
    setattr(Config, name, value)
    # 尝试
    try:
        yield
    finally:
        # 恢复旧值
        setattr(Config, name, old_value)

# 上下文管理器（禁用梯度计算）
def no_grad():
    return using_config('enable_backprop', False)

# 变量类
class Variable:
    # 数组优先级，确保变量类在数组运算中优先级高于数组
    __array_priority__ = 200
    # 初始化
    def __init__(self, data, name=None):
        # 判断数据类型, 只支持numpy数组
        if data is not None:
            if not isinstance(data, np.ndarray):
                raise TypeError('{} is not supported'.format(type(data)))

        # 记录数据
        self.data = data                       # 记录数据
        self.name = name
        self.grad = None                       # 记录梯度
        self.creator = None                    # 记录函数
        self.generation = 0

        # shape获取
        @property
        def shape(self):
            return self.data.shape

        # dtype获取
        @property
        def dtype(self):
            return self.data.dtype

        # ndim获取
        @property
        def ndim(self):
            return self.data.ndim

        # size获取
        @property
        def size(self):
            return self.data.size

        # 实现len()函数
        def __len__(self):
            return len(self.data)

        # 实现print()函数
        def __repr__(self):
            if self.data is None:
                return 'variable(None)'
            p = str(self.data).replace('\n', '\n' + ' ' * 9)
            return 'variable(' + p + ')'

    def set_creator(self, func):             # 设置函数
        self.creator = func
        self.generation = func.generation + 1

    # 清空梯度
    def cleargrad(self):
        self.grad = None

    # 反向传播
    def backward(self, retain_grad=False):
        """
        retain_grad: 保留梯度
        """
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

            # 释放梯度
            if not retain_grad:
                for y in f.outputs:
                    y().grad = None

# 变量转换函数, 如果不是变量则转换为变量
def as_variable(obj):
    if isinstance(obj, Variable):
        return obj
    return Variable(obj)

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

        # 如果启用反向传播则记录generation
        if Config.enable_backprop:
            # 记录generation
            self.generation = max([x.generation for x in inputs])

            # 设置创建函数关系
            for output in outputs:
                output.set_creator(self)

            # 保存输入和输出
            self.inputs = inputs

            # 保存输出（使用弱引用）
            self.outputs = [weakref.ref(output) for output in outputs]

        # 返回输出, 如果只有一个输出则返回单个输出
        return outputs if len(outputs) > 1 else outputs[0]

    def forward(self, xs):
        raise NotImplementedError()

    def backward(self, gys):
        raise NotImplementedError()

# 平方函数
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


# 加法运算
class Add(Function):
    def forward(self, x0, x1):
        y = x0 + x1
        return y

    def backward(self, gy):
        return gy, gy

# 加法函数
def add(x0, x1):
    return Add()(x0, x1)

# 乘法运算
class Mul(Function):
    def forward(self, x0, x1):
        y = x0 * x1
        return y

    def backward(self, gy):
        x0, x1 = self.inputs[0].data, self.inputs[1].data
        gx0 = gy * x1
        gx1 = gy * x0
        return gx0, gx1

# 乘法函数
def mul(x0, x1):
    return Mul()(x0, x1)

# 取负数
class Neg(Function):
    def forward(self, x):
        return -x

    def backward(self, gy):
        return -gy

# 取负数函数
def neg(x):
    return Neg()(x)

# 减法运算
class Sub(Function):
    def forward(self, x0, x1):
        y = x0 - x1
        return y

    def backward(self, gy):
        return gy, -gy

# 减法函数
def sub(x0, x1):
    return Sub()(x0, x1)

# 右减法函数
def rsub(x0, x1):
    return Sub()(x1, x0)


# 除法运算
class Div(Function):
    def forward(self, x0, x1):
        y = x0 / x1
        return y

    def backward(self, gy):
        x0, x1 = self.inputs[0].data, self.inputs[1].data
        gx0 = gy / x1
        gx1 = gy * (-x0 / x1 ** 2)
        return gx0, gx1

# 除法函数
def div(x0, x1):
    return Div()(x0, x1)

# 右除法函数
def rdiv(x0, x1):
    return Div()(x1, x0)

# 幂运算
class Pow(Function):

    def __init__(self, c):
        self.c = c

    def forward(self, x):
        y = x ** self.c
        return y

    def backward(self, gy):
        x = self.inputs[0].data
        c = self.c

        gx = c * x ** (c - 1) * gy
        return gx

# 幂运算函数
def pow(x, c):
    return Pow(c)(x)


# 运算符重载
Variable.__add__ = add
Variable.__radd__ = add
Variable.__mul__ = mul
Variable.__rmul__ = mul
Variable.__neg__ = neg
Variable.__sub__ = sub
Variable.__rsub__ = rsub
Variable.__div__ = div
Variable.__rdiv__ = rdiv
Variable.__pow__ = pow


