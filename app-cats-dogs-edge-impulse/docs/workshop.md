# Egde Impulse workshop

## Introductions

![Alt text](assets/ei_logo.png)

Edge Impulse Studio is a web-based platform for building, training, and deploying machine learning models to edge devices. It features a browser interface and also supports interaction through many developer tools, including APIs, CLIs, and libraries such as the Python SDK.

During the workshop, participants will connect to the `Alif Ensemble AI/ML AppKit`, prepare the dataset from the combination of the ready one and images taken using the onboard camera, train an image classification model, and deploy it.

## Prerequisits

For this workshop, there will be needed: `Alif Ensemble AI/ML AppKit`, a free account on [Edge Impulse site](https://studio.edgeimpulse.com/signup) (you just need to fill the sign-up form and later activate the account in your mailbox), `Edge Impulse Linux CLI`, and `Alif Security Toolkit`. The process of installing the last two components is explained below (it assumes that `Python 3` is already installed).

### Edge Impulse Linux CLI

At the beginning, you need to install `Node.js` version 22. You can do it by running:

```bash

curl -sL https://deb.nodesource.com/setup_22.x | sudo -E bash -

sudo apt-get install -y nodejs

```

After that, you can confirm that the proper version was installed with:

```bash

node -v

```

output should look similar to this:

```bash

v22.X.X

```

After that, you have to check where the `Node` was installed:

```bash

npm config get prefix

```

and if this outputs:

```bash

/usr/local/

```

Next change npm's default directory:

```bash

mkdir ~/.npm-global

npm config set prefix '~/.npm-global'

echo 'export PATH=~/.npm-global/bin:$PATH' >> ~/.profile

```

Or if you use `zsh` instead of `bash`:

```bash

mkdir ~/.npm-global

npm config set prefix '~/.npm-global'

echo 'export PATH=~/.npm-global/bin:$PATH' >> ~/.zprofile

```

Now you can install the `Edge Impulse Linux CLI` tools via:

```bash

npm install -g edge-impulse-cli

```

If you encountered any difficulties during the installation process, don't hesitate to ask the workshop facilitator or check [this Troubleshooting page](https://docs.edgeimpulse.com/tools/clis/edge-impulse-cli/installation#troubleshooting).

### Alif Security Toolkit

Navigate to [this site](https://alifsemi.com/support/kits/ensemble-e7appkit/) and go to the `Alif Security Toolkit` tab and download the package for Linux:

![Alt text](assets/alif_security_toolkit_download_page.png)

Extract the archive and set an environmental variable `SETOOLS_ROOT` by running:

```bash

export SETOOLS_ROOT="/absolute/path/to/app-release-exec-linux"

```

Before flashing the board, check which pins are connected on jumper J15. For this task, pins 1-3 and 2-4 have to be connected, like in the image below:

![Alt text](assets/j15_flash_setup.png)

Then you need to download [the Edge Impulse firmware binary](https://cdn.edgeimpulse.com/firmware/alif-e7-gen2.zip), unzip it, and from the unzipped folder, you need to add execution permissions to the flashing script and then run it:

```bash

chmod +x flash.sh

./flash.sh HE

```
This will flash your device with EdgeImpulse firmware responsible for communication with EI daemon.

Now the device is ready to be connected to the Edge Impulse site and be used in projects.

## Creating a new project and connecting the device

After logging in to the `Edge Impulse` site, you will be on the `Dashboard` tab. Here you can change the name of your project and this project description. Alternatively, you can click on your profile icon in the upper-right corner and click "Create new project".

When you finish initial project setup, you can click on the "Devices" tab on the left side. Now you can connect the board to this project, so it can be used for collecting data. First thing you need to do is to connect pins 3-5 and 4-6 on jumper J15:

![Alt text](assets/j15_debug_setup.png)

Then you need to run this command to connect to the Edge Impulse cloud:

```bash

edge-impulse-daemon

```

You will be prompted with a request for credentials, so you should pass your login inforamtions. After successful login, you should see two serial ports enumerated for devices. If so, select the second entry from the list. If the connection was successful, you should see something similar to this:

```bash

[SER] Connecting to /dev/ttyACM1

[SER] Serial is connected, trying to read config...

[SER] Retrieved configuration

[SER] Device is running AT command version 1.8.0

```

Then, if you have more than one project, you will be asked which project you want to connect the device to, and how you want to name the device. If everything went as intended, you should see something like this on your terminal:

```bash

[WS ] Device "<your-device-name>" is now connected to project "<your-project-name>". To connect to another project, run `edge-impulse-daemon --clean`.

[WS ] Go to https://studio.edgeimpulse.com/studio/839479/acquisition/training to build your machine learning model!

```

Also, you can now see your board in the "Devices" tab in your project.

## Building dataset

The next thing you need to do is build a dataset. You will build an image classifier that will be able to differentiate between cats and dogs. For this, the dataset with a publicly available set of images presenting pets will be needed, and additionally you will be able to create some images with the Alif board.

### Downloading "Cats and Dogs" dataset

First thing you need to do is to download the [`Kagle Cats and Dogs Dataset`](https://www.microsoft.com/en-us/download/details.aspx?id=54765). After unzipping it, you can proceed to the "Data acquisition" tab at the Edge Impulse site and click `Add data` and then `Upload data`. In `Upload mode` select `Select individual files` then click `Choose Files`, go to the directory with the images and select the proper images with `Shift + arrow down`. In `Upload into category` select `Automatically split between training and testing` and in `Label` select `Entry label` and enter "dog" or "cat" accordingly.

### Adding images from the device

Besides importing images, Edge Impulse provides the utility to collect data directly from a connected device. Still in "Data acquisition" tab in "Collect data" tab, sellect the previosuly connected device by its given name. Change the sensor to the camera with the highest resolution. In the `workshop/media` directory, you can find some example images. Open an image, enter a proper label, and then point at the pet in the image with the camera on board. When you have a proper frame, click `Start sampling`. After that, the image should be at the top of the dataset list. From there, you can change its name, move it to a test or train set, or remove it from the dataset. Try to create a few samples with this method.

## Creating Impulse

When you have your dataset ready, you can proceed with creating the impulse. Go to the `Experiment` tab and click `Create new impulse` - you will be transferred to the `Create Impulse` tab. Your impulse should already identify that the input will be the image data. You can customize the input image width and height (for this workshop, it should be 96x96) and the resize mode. You can choose between three of those - "Fit shortest axis", "Fit longest axis", and "Squash". Clicking on every one will present how the method works on a pictogram at the left. For this workshop, you should pick the "Squash" method.

The next step is to pick the processing block. As the image data will be used, pick the "Image" method. This will preprocess and normalize the image data, and optionally reduce its color depth.

Now you can select the learning block. For this use case, the best fitting option will be the `Transfer Learning (Images)`, as this will provide you with the pre-trained image classification model, which you will fine-tune on the cats and dogs dataset.

Completing those steps should cause the impulse to automatically recognize two output features: cats and dogs. Now you can save this impulse and go to the `Image` tab. Here you can see how the image preprocessing works in practice. In upper-corner you can pick an image from the dataset, and you will be able to see the raw image and its pocessed version. You can also pick the color depth for this impulse here. There are two options: RGB and Greyscale. You can leave the RGB here. The last thing is to click the `Save parameters` button, and this will move you to the `Generate features` tab, from where you just click `Generate features`. After the feature generation process finishes, you can wait a bit longer, so the feature explorer graph will appear. After that, you are good to proceed with the model training.

## Training the model

From the list on the left side, pick the `Transfer learning` tab. Now you can choose the Neural network architecture and training parameters. For the training settings, the best approach is to experiment with the settings. You can start with the default ones, but you are encouraged to try different ones in order to obtain the highest accuracy.

If you click on the `Choose a different model`, you will be presented with a menu with a variety of models from which you can pick one. For this workshop, you will choose the `MobileNetV2 96x96`, but you can pick one of the six available there in order to search for the best fit for the use case.

When you pick your model architecture and training parameters, you should click the `Save & train` button. You can follow the training progress with the logs on the right side. After training is done, you will see the model summary (you can switch between "Unoptimized (float32)" and "Quantized (int8)" versions of the model) with its accuracy and loss values, confusion matrix, metrics, and on-device estimated performance. You can also display training graphs, which will present the loss value on train and test set over epochs.

## Testing the model

When the model is trained, you can test your model in a few different ways. You can go to the `Live classification` tab, where you can pick an image from the test set and perform classification on this image, or you can use the Alif board in order to create a new image and run classification on this image as well.

The other option is to go to the `Model testing` tab and click `Classify all`. This will run a classification task on all the images from the test set. This will once again present you with the results similar to those from the training part.

## Deployment of the model

Now you are going to deploy the trained model on the `Alif Ensemble AI/ML kit`. For this, you need to go to the `Deployment` tab. You need to click the `Search deployment options` button and choose "Ethos-U55-128 Open CMSIS Pack". Below, you also need to pick the model optimization method. Here, you need to choose the "TensorFlow Lite" option and select the "Quantized (int8)" option, if needed. After that, just click `Build` and download the package when the building is finished.

For the next step, you will need the [`CMSIS-Toolbox`](https://open-cmsis-pack.github.io/cmsis-toolbox/installation/#manual-setup). After unzipping the deployment package, you should have the three files: two `.pack` files and `.cproject.yml` file. This last one you should copy to the `app-ocr-edge-impulse` directory, and then you should provide its name in the ocr-ei.cproject.yml file in the layers section. The two .pack files you should add with the cpackget tool from `Cmsis-Toolbox`, by running:

```bash

./cpackget add <path_to_your_pack_file>

```

Now you can proceed to building the solution. For this, you will need the `Arm Keil Studio Pack (MDK v6)` VSCode extension pack. You can find it by typing this name in the extension tab in VSCode and then clicking install. The CMSIS icon should appear in the panel on the left. You can click on it and then by clicking the hammer icon you will build the soultion. The only step left now will be to flash the board. For this, first open the `settings.json` file and edit this line:

```bash

"alif.setools.root": "/path/to/your/app-release-exec-linux/"

```

with your actual path. After that, click `F1` and search for `Tasks: Run Task`. After clicking on it, find `Program with Security Toolkit (select COM port)`, the flashing procces will start, and you will be prompted with the question about the port, just choose the last one.
