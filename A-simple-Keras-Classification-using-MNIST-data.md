
# Shallow Neural Network in Keras

Build a shallow neural network to classify MNIST digits

#### Set seed for reproducibility


```python
import numpy as np
np.random.seed(42)
```

#### Load dependencies


```python
import keras
from keras.datasets import mnist
from keras.models import Sequential
from keras.layers import Dense
from keras.optimizers import SGD
```



#### Load data


```python
(X_train, y_train), (X_test, y_test) = mnist.load_data()
```


```python
y_test
```




#### Preprocess data


```python
X_train = X_train.reshape(60000, 784).astype('float32')
X_test = X_test.reshape(10000, 784).astype('float32')
```
          




```python
n_classes = 10
y_train = keras.utils.to_categorical(y_train, n_classes)
y_test = keras.utils.to_categorical(y_test, n_classes)
```




#### Design neural network architecture


```python
model = Sequential()
model.add(Dense(64, activation='relu', input_shape=(784,)))
model.add(Dense(10, activation='softmax'))
```


```python
model.summary()
```

    _________________________________________________________________
    Layer (type)                 Output Shape              Param #   
    =================================================================
    dense_1 (Dense)              (None, 64)                50240     
    _________________________________________________________________
    dense_2 (Dense)              (None, 10)                650       
    =================================================================
    Total params: 50,890
    Trainable params: 50,890
    Non-trainable params: 0
    _________________________________________________________________





#### Configure model


```python
model.compile(loss='mean_squared_error', optimizer=SGD(lr=0.01), metrics=['accuracy'])
```

#### Train!


```python
model.fit(X_train, y_train, batch_size=128, epochs=20, verbose=1, validation_data=(X_test, y_test))
```

    Train on 60000 samples, validate on 10000 samples
    Epoch 1/20
    60000/60000 [==============================] - 1s 16us/step - loss: 0.0902 - acc: 0.1249 - val_loss: 0.0894 - val_acc: 0.1490
    Epoch 2/20
    60000/60000 [==============================] - 1s 14us/step - loss: 0.0885 - acc: 0.1840 - val_loss: 0.0876 - val_acc: 0.2124
    Epoch 3/20
    60000/60000 [==============================] - 1s 12us/step - loss: 0.0866 - acc: 0.2402 - val_loss: 0.0856 - val_acc: 0.2684
    Epoch 4/20
    60000/60000 [==============================] - 1s 13us/step - loss: 0.0844 - acc: 0.2898 - val_loss: 0.0833 - val_acc: 0.3153
    Epoch 5/20
    60000/60000 [==============================] - 1s 13us/step - loss: 0.0820 - acc: 0.3413 - val_loss: 0.0808 - val_acc: 0.3703
    Epoch 6/20
    60000/60000 [==============================] - 1s 12us/step - loss: 0.0795 - acc: 0.3975 - val_loss: 0.0781 - val_acc: 0.4304
    Epoch 7/20
    60000/60000 [==============================] - 1s 10us/step - loss: 0.0767 - acc: 0.4551 - val_loss: 0.0752 - val_acc: 0.4881
    Epoch 8/20
    60000/60000 [==============================] - 1s 11us/step - loss: 0.0738 - acc: 0.5057 - val_loss: 0.0722 - val_acc: 0.5386
    Epoch 9/20
    60000/60000 [==============================] - 1s 12us/step - loss: 0.0708 - acc: 0.5485 - val_loss: 0.0691 - val_acc: 0.5776
    Epoch 10/20
    60000/60000 [==============================] - 1s 14us/step - loss: 0.0677 - acc: 0.5881 - val_loss: 0.0659 - val_acc: 0.6124
    Epoch 11/20
    60000/60000 [==============================] - 1s 11us/step - loss: 0.0646 - acc: 0.6184 - val_loss: 0.0627 - val_acc: 0.6359
    Epoch 12/20
    60000/60000 [==============================] - 1s 11us/step - loss: 0.0614 - acc: 0.6424 - val_loss: 0.0594 - val_acc: 0.6573
    Epoch 13/20
    60000/60000 [==============================] - 1s 13us/step - loss: 0.0583 - acc: 0.6625 - val_loss: 0.0563 - val_acc: 0.6793
    Epoch 14/20
    60000/60000 [==============================] - 1s 11us/step - loss: 0.0552 - acc: 0.6860 - val_loss: 0.0532 - val_acc: 0.7053
    Epoch 15/20
    60000/60000 [==============================] - 1s 14us/step - loss: 0.0523 - acc: 0.7095 - val_loss: 0.0503 - val_acc: 0.7257
    Epoch 16/20
    60000/60000 [==============================] - 1s 11us/step - loss: 0.0496 - acc: 0.7290 - val_loss: 0.0476 - val_acc: 0.7434
    Epoch 17/20
    60000/60000 [==============================] - 1s 13us/step - loss: 0.0471 - acc: 0.7471 - val_loss: 0.0451 - val_acc: 0.7590
    Epoch 18/20
    60000/60000 [==============================] - 1s 12us/step - loss: 0.0448 - acc: 0.7607 - val_loss: 0.0429 - val_acc: 0.7755
    Epoch 19/20
    60000/60000 [==============================] - 1s 11us/step - loss: 0.0427 - acc: 0.7742 - val_loss: 0.0408 - val_acc: 0.7874
    Epoch 20/20
    60000/60000 [==============================] - 1s 12us/step - loss: 0.0408 - acc: 0.7852 - val_loss: 0.0390 - val_acc: 0.7981





    <keras.callbacks.History at 0xb2ae0cb38>




```python
model.evaluate(X_test, y_test)
```

    10000/10000 [==============================] - 0s 16us/step





    [0.038969277572631834, 0.7981]


