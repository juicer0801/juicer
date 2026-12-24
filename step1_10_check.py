import numpy as np
import unittest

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
            f = funcs.pop()
            x, y = f.input, f.output
            x.grad = f.backward(y.grad)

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
    def __call__(self, input):             # 函数调用
        x = input.data
        y = self.forward(x)
        output = Variable(as_array(y))
        output.set_creator(self)
        self.input = input
        self.output = output
        return output

    def forward(self, x):                  # 前向传播
        raise NotImplementedError()

    def backward(self, gy):                # 反向传播
        raise NotImplementedError()

# 幂运算函数
class Square(Function):
    def forward(self, x):                  # 前向传播
        return x ** 2

    def backward(self, gy : Variable) -> Variable:                # 反向传播
        x = self.input.data
        gx = 2 * x * gy
        return gx

# 幂运算
def square(x):
    return Square()(x)

# 指数函数
class Exp(Function):
    def forward(self, x):                  # 前向传播
        return np.exp(x)

    def backward(self, gy : Variable) -> Variable:                # 反向传播
        x = self.input.data
        gx = np.exp(x) * gy
        return gx

# 指数运算
def exp(x):
    return Exp()(x)


# 数值微分
def numerical_diff(f, x, eps: float | int=1e-4) -> Variable:
    x0 = Variable(x.data - eps)
    x1 = Variable(x.data + eps)
    return (f(x1).data - f(x0).data) / (2 * eps)



# 单元测试,继承unittest.TestCase，该类用于创建测试用例
class SquareTest(unittest.TestCase):
    # 测试前向传播
    def test_forward(self):
        x = Variable(np.array(2.0))
        y = square(x)
        expected = np.array(4.0)
        # 断言，判断y.data是否等于expected
        self.assertEqual(y.data, expected)

    # 测试反向传播
    def test_backward(self):
        x = Variable(np.array(3.0))
        y = square(x)
        y.backward()
        expected = np.array(6.0)
        # 断言，判断x.grad是否等于6.0
        self.assertEqual(x.grad, expected)

    # 梯度检查
    def test_gradient_check(self):
        x = Variable(np.random.rand(1))
        y = square(x)
        y.backward()
        num_grad = numerical_diff(square, x)
        # 断言，判断x.grad是否等于num_grad
        self.assertEqual(x.grad, num_grad)


#测试
if __name__ == '__main__':
    A = Square()
    B = Exp()
    C = Square()

    x = Variable(np.array(0.5))
    a = A(x)
    b = B(a)
    y = C(b)

    y.grad = np.array(1.0)
    b.grad = C.backward(y.grad)
    a.grad = B.backward(b.grad)
    x.grad = A.backward(a.grad)
    print(x.grad)
