"""Private socket protocol between DP Python3.9 and MetaWorld Python3.11."""
import pickle
import struct
import numpy as np


def encode(value):
    # NumPy1 and NumPy2 use different pickle module paths. Send only ordinary
    # Python containers/bytes so neither environment imports the other's NumPy.
    if isinstance(value, np.ndarray):
        return {'__ndarray__': True, 'dtype': value.dtype.str,
                'shape': value.shape, 'data': value.tobytes()}
    if isinstance(value, dict):
        return {k: encode(v) for k,v in value.items()}
    if isinstance(value, (tuple, list)):
        return [encode(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def decode(value):
    if isinstance(value, dict) and value.get('__ndarray__') is True:
        return np.frombuffer(value['data'], dtype=value['dtype']).reshape(value['shape']).copy()
    if isinstance(value, dict):
        return {k: decode(v) for k,v in value.items()}
    if isinstance(value, list):
        return [decode(v) for v in value]
    return value


def receive(sock):
    def exact(n):
        chunks = []
        while n:
            chunk = sock.recv(n)
            if not chunk:
                raise EOFError('MetaWorld bridge closed')
            chunks.append(chunk)
            n -= len(chunk)
        return b''.join(chunks)
    length = struct.unpack('!Q', exact(8))[0]
    if length > 32 * 1024 * 1024:
        raise ValueError('Oversized bridge message')
    return decode(pickle.loads(exact(length)))


def send(sock, value):
    data = pickle.dumps(encode(value), protocol=4)
    sock.sendall(struct.pack('!Q', len(data)) + data)
