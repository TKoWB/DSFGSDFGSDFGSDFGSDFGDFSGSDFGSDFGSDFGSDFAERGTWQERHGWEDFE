import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.callbacks import EarlyStopping, Callback
from tensorflow.keras.datasets import cifar10
import time

class TimingCallback(Callback):
    def on_train_begin(self, logs=None):
        self.start_time = time.time()

    def on_train_end(self, logs=None):
        self.total_time = time.time() - self.start_time

(x_train, y_train), (x_test, y_test) = cifar10.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

baseline_model = models.Sequential([
    layers.Input(shape=(32, 32, 3)),
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

baseline_model.compile(optimizer=optimizers.SGD(learning_rate=0.01),
                       loss='sparse_categorical_crossentropy',
                       metrics=['accuracy'])

early_stop_base = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
time_cb_base = TimingCallback()

history_base = baseline_model.fit(
    x_train, y_train, 
    epochs=50, 
    validation_data=(x_test, y_test), 
    callbacks=[early_stop_base, time_cb_base],
    verbose=1
)

baseline_model.save('baseline_model.h5')

print("\n--- KET QUA MO HINH CO BAN ---")
print("Training loss:", history_base.history['loss'][-1])
print("Validation accuracy:", history_base.history['val_accuracy'][-1])
print("Thoi gian train (giay):", time_cb_base.total_time)
print("So epoch convergence:", len(history_base.epoch))