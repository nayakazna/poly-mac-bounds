import numpy as np

IRREDUCIBLE_POLY = {
    8: 0x11D,
    12: 0x1053,
    16: 0x1100B,
    32: 0x10000008D,
    128: (1 << 128) | 0x87,
}


class GF2n:
    def __init__(self, n, modulus=None):
        self.n = n
        self.modulus = modulus or IRREDUCIBLE_POLY[n]
        self.size = 1 << n
        self.zero, self.one = 0, 1
        self.name = f"GF(2^{n})"

    def add(self, a, b):
        return a ^ b

    sub = add

    def neg(self, a):
        return a

    def mul(self, a, b):
        product = 0
        while b:
            if b & 1:
                product ^= a
            b >>= 1
            a <<= 1
            if (a >> self.n) & 1:
                a ^= self.modulus
        return product

    def inv(self, a):
        u, v, coeff_u, coeff_v = a, self.modulus, 1, 0
        while u != 1:
            shift = u.bit_length() - v.bit_length()
            if shift < 0:
                u, v, coeff_u, coeff_v, shift = v, u, coeff_v, coeff_u, -shift
            u ^= v << shift
            coeff_u ^= coeff_v << shift
        return coeff_u

    def rand(self, rng):
        return rng.getrandbits(self.n)


class GFp:
    def __init__(self, p, name=None):
        self.p = self.size = p
        self.zero, self.one = 0, 1
        self.name = name or f"GF({p})"

    def add(self, a, b):
        return (a + b) % self.p

    def sub(self, a, b):
        return (a - b) % self.p

    def neg(self, a):
        return (-a) % self.p

    def mul(self, a, b):
        return (a * b) % self.p

    def inv(self, a):
        return pow(a, -1, self.p)

    def rand(self, rng):
        return rng.randrange(self.p)


def is_irreducible(n, modulus):
    field = GF2n(n, modulus)

    def x_to_2_pow(k):
        x = 2
        for _ in range(k):
            x = field.mul(x, x)
        return x

    def binary_poly_gcd(a, b):
        while b:
            while a and a.bit_length() >= b.bit_length():
                a ^= b << (a.bit_length() - b.bit_length())
            a, b = b, a
        return a

    if x_to_2_pow(n) != 2:
        return False
    prime_divisors = [q for q in range(2, n + 1)
                      if n % q == 0 and all(q % d for d in range(2, q))]
    return all(binary_poly_gcd(modulus, x_to_2_pow(n // q) ^ 2) == 1 for q in prime_divisors)


class GF2nVec:
    def __init__(self, n, modulus=None):
        field = GF2n(n, modulus)
        assert is_irreducible(n, field.modulus)
        self.n, self.size, self.scalar, self.name = n, 1 << n, field, field.name
        order = (1 << n) - 1
        for generator in range(2, 1 << n):
            exp_table, x = np.zeros(2 * order, dtype=np.int64), 1
            is_primitive = True
            for i in range(order):
                exp_table[i] = x
                x = field.mul(x, generator)
                if x == 1 and i < order - 1:
                    is_primitive = False
                    break
            if is_primitive:
                break
        exp_table[order:] = exp_table[:order]
        log_table = np.zeros(1 << n, dtype=np.int64)
        log_table[exp_table[:order]] = np.arange(order)
        self.exp_table, self.log_table = exp_table, log_table

    def add(self, a, b):
        return a ^ b

    sub = add

    def mul(self, a, b):
        product = self.exp_table[self.log_table[a] + self.log_table[b]]
        return np.where((a == 0) | (b == 0), 0, product)

    def rand(self, rng, shape):
        return rng.integers(0, self.size, shape, dtype=np.int64)


class GFpVec:
    def __init__(self, p):
        self.p = self.size = p
        self.scalar = GFp(p)
        self.name = f"GF({p})"

    def add(self, a, b):
        return (a + b) % self.p

    def sub(self, a, b):
        return (a - b) % self.p

    def mul(self, a, b):
        return (a * b) % self.p

    def rand(self, rng, shape):
        return rng.integers(0, self.p, shape, dtype=np.int64)


def poly_trim(field, coeffs):
    while coeffs and coeffs[-1] == field.zero:
        coeffs.pop()
    return coeffs


def poly_mod(field, dividend, divisor):
    remainder = poly_trim(field, dividend[:])
    lead_inv = field.inv(divisor[-1])
    while len(remainder) >= len(divisor):
        factor = field.mul(remainder[-1], lead_inv)
        offset = len(remainder) - len(divisor)
        if factor != field.zero:
            for i, coeff in enumerate(divisor):
                remainder[i + offset] = field.sub(remainder[i + offset], field.mul(factor, coeff))
        remainder.pop()
        poly_trim(field, remainder)
    return remainder


def poly_gcd(field, a, b):
    a, b = poly_trim(field, a[:]), poly_trim(field, b[:])
    while b:
        a, b = b, poly_mod(field, a, b)
    if a:
        lead_inv = field.inv(a[-1])
        a = [field.mul(c, lead_inv) for c in a]
    return a


def poly_mul_linear(field, coeffs, root):
    product = [field.zero] * (len(coeffs) + 1)
    for i, c in enumerate(coeffs):
        product[i + 1] = field.add(product[i + 1], c)
        product[i] = field.sub(product[i], field.mul(c, root))
    return product


def poly_hash(field, key, blocks):
    acc = field.zero
    for block in reversed(blocks):
        acc = field.mul(field.add(acc, block), key)
    return acc


def poly_hash_vec(vec_field, keys, blocks):
    acc = np.zeros_like(keys)
    for block in reversed(blocks):
        acc = vec_field.mul(vec_field.add(acc, block), keys)
    return acc
