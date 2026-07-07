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

improved_model = models.Sequential([
    layers.Input(shape=(32, 32, 3)),
    layers.Conv2D(32, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.Conv2D(32, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.3),
    layers.Conv2D(64, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.3),
    layers.Flatten(),
    layers.Dense(128),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.Dropout(0.4),
    layers.Dense(10, activation='softmax')
])

improved_model.compile(optimizer=optimizers.Adam(learning_rate=0.001),
                       loss='sparse_categorical_crossentropy',
                       metrics=['accuracy'])

early_stop_imp = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
time_cb_imp = TimingCallback()

history_imp = improved_model.fit(
    x_train, y_train, 
    epochs=50, 
    validation_data=(x_test, y_test), 
    callbacks=[early_stop_imp, time_cb_imp],
    verbose=1
)

improved_model.save('improved_model.h5')

print("\n--- KET QUA MO HINH CAI TIEN ---")
print("Training loss:", history_imp.history['loss'][-1])
print("Validation accuracy:", history_imp.history['val_accuracy'][-1])
print("Thoi gian train (giay):", time_cb_imp.total_time)
print("So epoch convergence:", len(history_imp.epoch))