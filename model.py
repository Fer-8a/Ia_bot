from keras.models import load_model  # TensorFlow is required for Keras to work
from PIL import Image, ImageOps  # Install pillow instead of PIL
import numpy as np



def get_class(model_path, labels_path, image_path):

    # Disable scientific notation for clarity
    np.set_printoptions(suppress=True)

    # Aqui carga el modelo entrenado
    model = load_model(model_path, compile=False)

    # aqui abre el archivo lavels.txt y lo lee
    class_names = open(labels_path, "r").readlines()

    #Esta linea crea una caja de datos para una imagen de 224x224 pixeles con colores, para usarlo en el modelo
    data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)

    # remplaza <IMAGE_PATH> con la ruta de la imagen a predecir
    image = Image.open(image_path).convert("RGB")

    # le cambia el tamaño a la imagen para ser 224x224 pixeles y la guarda en la variable image
    size = (224, 224)
    image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)

    # esta linea transforma la imagen en una lista de numeros para que el modelo pueda leerla
    image_array = np.asarray(image)

    # regresa la imagen a su forma original. el np.float se asegura de que los datos sean decimales y tengan el formato correcto
    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1

    # esta linea guarda la imagen dentro de la caja de datos
    data[0] = normalized_image_array

    # esta linea ejecuta la prediccion. la primera linea analiza la imagen que esta en la caja de datos
    #la segunda linea busca el numero mas alto en la prediccion
    #la tercera linea busca el nombre de la clase que corresponde a ese numero
    #la cuarta linea busca la confianza de la prediccion entre 0 y 1 donde 1 es 100% seguro 
    prediction = model.predict(data)
    index = np.argmax(prediction)
    class_name = class_names[index]
    confidence_score = prediction[0][index]

    # Esta linea imprime el nombre de la clase y el [2:] 
    # es para saltarse los primeros dos caracteres del nombre (a veces hay un número o espacio al inicio en el archivo de clases)
    #despues el end="" es para que no haga un salto de linea y pueda imprimir la confianza en la misma linea
    #y la ultima linea imprime la confianza de la prediccion
    # print("Class:", class_name[2:], end="")
    # print("Confidence Score:", confidence_score)


    return class_name[2:], confidence_score


