import java.util.Arrays;
import java.lang.Math;
import java.io.BufferedReader;
import java.io.FileReader;
import java.io.BufferedWriter;
import java.io.FileWriter;
import java.io.IOException;
import java.util.Scanner;
import java.util.Random;


/*
 * Author: Arthur Harrelson
 * Student Number: 10411090
 * Date: 10/13/25
 * Description: This program is part 1 of Assignment 2 in CSC 475. It implements a 
 * fully connected feed forward neural network using the stochastic gradient descent algorithm
 * and back propagation. A Network object is given weights and biases. Functionality to create
 * a Network object with random initial weights and biases is yet to be implemented.
 */

public class NeuralNetwork
{
    public static void main(String[] args) 
	{

        // chosen network parameters
		int[] sizes = {784,64,10};
        int batchSize = 10;
        int numTrainingCases = 60000;
		int numBatches = numTrainingCases / batchSize;
		double eta = 3.0;
        int numEpochs = 30;

          
        Network network = null;
        DataLoader dataLoader = DataLoader.getInstance();
        UserMenu menu = UserMenu.getInstance();
        menu.displayMenu();
        while(menu.choice != 0)
        {
            switch(menu.choice)
            {
                case 1: 
                    System.out.println("Training a new network...");
                    network = new Network(sizes, batchSize, numBatches,eta);
                    network.randomizeValues(); //randomize weights and biases
                    System.out.println("network created.\nReading training data...");

                    dataLoader.loadMNIST("mnist_train.csv");
                    network.loadTrainingData(dataLoader.trainingData, dataLoader.trainingExpected);

                    network.train(numEpochs);

                    break;
                case 2:
		            String readFile = menu.promptFilename();
                    System.out.println("Loading network from " + readFile + "...");
                    dataLoader.loadNetwork(readFile);
                    network = new Network(sizes, batchSize, numBatches, eta, dataLoader.weights, dataLoader.biases);
                    dataLoader.loadMNIST("mnist_train.csv");
                    network.loadTrainingData(dataLoader.trainingData, dataLoader.trainingExpected);

                    break;
                case 3:
                    System.out.println("Displaying accuracy on training data...");
                    network.runData("train", false);

                    break;
                case 4:
                    System.out.println("Displaying accuracy on testing data...");
                    if(!network.testDataLoaded)
                    {
                        dataLoader.loadMNIST("mnist_test.csv");
                        network.loadTestingData(dataLoader.testingData, dataLoader.testingExpected);
                        network.testDataLoaded = true;
                    }
                    
                    network.runData("test", false);

                    break;
                case 5:
                    System.out.println("Displaying images and labels for testing data...");
                    if(!network.testDataLoaded)
                    {
                        dataLoader.loadMNIST("mnist_test.csv");
                        network.loadTestingData(dataLoader.testingData, dataLoader.testingExpected);
                        network.testDataLoaded = true;
                        network.runData("test", true);
                    }
                    menu.displayImages(network.testData, false);

                    break;
                case 6:
                    System.out.println("Displaying misclassified testing data...");
                    if(!network.testDataLoaded)
                    {
                        dataLoader.loadMNIST("mnist_test.csv");
                        network.loadTestingData(dataLoader.testingData, dataLoader.testingExpected);
                        network.testDataLoaded = true;
                        network.runData("test", true);
                    }
                    menu.displayImages(network.testData, true);

                    break;
                case 7:
                    String writeFile = menu.promptFilename();
                    System.out.println("Saving the current network state to " + writeFile + "...");
                    dataLoader.saveNetwork(network, writeFile);
                    System.out.println("Network successfully saved to " + writeFile);
                    break;
            }
            menu.displayMenu();
        }
        System.out.println("Exiting...");
	}
}


// A Network class that models a network. The goal is to make it work for any amount of layers
// and nodes in each layer.
class Network 
{
	
	MNISTData trainData;
    MNISTData testData;
	int[] sizes; // array to represent the amount of neurons in each layer
	int numLayers;
	int miniBatchSize;
	int numMiniBatches; 
	double[][][] weights; // weight matrices
	double[][] biases; // biases matrix
	double[][] activations;  // the activation matrix
	double eta; //learning rate
    int[] digitOccurences;
    int[] correctDigits;
    int accuracyCount;
    boolean testDataLoaded = false;
	
	
	// Constructor for a normal Network where we want random initial weights and biases.
	public Network(int[] sizes, int batchSize, int numMiniBatches, double eta)
	{
		this.sizes = sizes;
		this.numLayers = sizes.length;
		this.miniBatchSize = batchSize;
        this.numMiniBatches = numMiniBatches;
		this.eta = eta;

        // instantiate weight matrix
        weights = new double[numLayers-1][][];
        for(int i = 0; i < numLayers-1; i++)
        {
            weights[i] = new double[sizes[i+1]][];
            for(int j = 0; j < sizes[i+1]; j++)
            {
                weights[i][j] = new double[sizes[i]];
            }
        }

        // instantiate bias matrix
        biases = new double[numLayers-1][];
        for(int i = 0; i < numLayers-1; i++)
        {
            biases[i] = new double[sizes[i+1]];
        }
		
		// instantiate activation matrix where each row is a layer and each column is the jth node in each layer.
		// this will be a jagged array where each row is a different size, dependent on the size of each layer
		activations = new double[numLayers][];
		for(int i = 0; i < numLayers; i++)
		{
			activations[i] = new double[sizes[i]];
		}
	}

    // a constructor for a network object that has pre loaded weights and biases
    public Network(int[] sizes, int batchSize, int numMiniBatches, double eta, double[][][] weights, double[][] biases)
    {
        this(sizes, batchSize, numMiniBatches, eta);
        this.weights = weights;
        this.biases = biases;
    }
	
    // randomizes weights and biases
	public void randomizeValues()
    {
        for(int i = 0; i < numLayers-1; i++)
        {
            for(int j = 0; j < sizes[i+1]; j++)
            {
                biases[i][j] = (Math.random()*2) - 1;
            }
        }

        for(int l = 0; l < numLayers-1; l++)
        {
            for(int j = 0; j < sizes[l+1]; j++)
            {
                for(int k = 0; k < sizes[l]; k++)
                {
                    weights[l][j][k] = (Math.random()*2) - 1;
                }
            }
        }
    }
	
	// takes in the training inputs and outputs and stores it in the TrainingData object
	public void loadTrainingData(double[][] trainingData, double[][] expectedVectors)
	{
		int numTrainingCases = numMiniBatches * miniBatchSize;
		trainData = new MNISTData(numTrainingCases, "train");
		trainData.loadData(trainingData, expectedVectors);
	}

    public void loadTestingData(double[][] testingData, double[][] expectedVectors)
    {
        int numTestingCases = 10000;
        testData = new MNISTData(numTestingCases, "test");
        testData.loadData(testingData, expectedVectors);
    }
	
	private double sigmoid(double z)
	{
		return 1/(1 + Math.pow(Math.E, -1 * z));
	}

	private void feedForward(String dataType)
	{
        MNISTData dataSet;
		double[][] w = null;
		double[] b = null;
		double[] a0 = null;
		double dotProductSum;

        if(dataType.equals("train"))
            dataSet = trainData;
        else 
            dataSet = testData;

		activations[0] = dataSet.getCase().data; //set inputs (activation vector of layer 0)
		
		for(int l = 1; l < numLayers; l++)
		{
			w = weights[l-1]; // offset the index
			b = biases[l-1];
			
			a0 = activations[l-1]; //activation vector of layer l-1
			
			// Loop through each row in w1 because a row contains the all the weights connected to one node
			// so this can be thought of as looping through each node in layer l
			for(int i = 0; i < this.sizes[l]; i++)
			{
				dotProductSum = 0.0;
				//this loop performs the dot product of the row in w1 and the activation vector of layer l-1
				for(int j = 0; j < w[i].length; j++)
				{
					dotProductSum += w[i][j] * a0[j];
				}
				activations[l][i] = sigmoid(dotProductSum + b[i]); // add bias and send to sigmoid function, then update activation matrix
			}
		}
	}
	
	// backPropagate takes in the vector of expected values from a trainingCase, works through the network backwards calculating
	// the weight and bias gradients, and then returning those values in the form of a Gradient object
	private Gradient backPropagate(double[] y)
	{
		int L = numLayers - 1;
		double sum;
		Gradient g = new Gradient(sizes, numLayers);
		
		// calculate biasGradients of final layer
		for(int j = 0; j < sizes[L]; j++)
		{
			g.biasGradients[L-1][j] = (activations[L][j] - y[j]) * activations[L][j] * (1 - activations[L][j]);
		}
		
        // calculate biasGradients of intermediate layers
		for(int l = L-1; l >= 1; l--)
		{
			for(int k = 0; k < sizes[l]; k++)
			{
				sum = 0;
				for(int j = 0; j < sizes[l+1]; j++)
				{
					sum += weights[l][j][k] * g.biasGradients[l][j];
				}
				g.biasGradients[l-1][k] = sum * activations[l][k] * (1 - activations[l][k]);
			}
		}
		
        // calculate weightGradients
		for(int l = L; l >= 1; l--) // 2, 1
		{
			for(int k = 0; k < sizes[l-1]; k++)
			{
				for(int j = 0; j < sizes[l]; j++)
				{
					g.weightGradients[l-1][j][k] = activations[l-1][k]*g.biasGradients[l-1][j]; 
				}
			}
		}
		
		return g;
	}

	
	// a helper function to sum the weight and bias gradients over a mini batch
	private Gradient sumGradients(Gradient[] step)
	{
		Gradient gSum = new Gradient(sizes, numLayers);
		double sum;
		
		// sum the weights
		for(int w = 0; w < gSum.weightGradients.length; w++)
		{
			for(int j = 0; j < gSum.weightGradients[w].length; j++)
			{
				for(int k = 0; k < gSum.weightGradients[w][j].length; k++)
				{
					sum = 0;
					// sum the corresponding weights for each training example
					for(int g = 0; g < step.length; g++)
					{
						sum += step[g].weightGradients[w][j][k];
					}
					gSum.weightGradients[w][j][k] = sum;
				}
			}
		}
		
		// sum the biases
		for(int l = 1; l < numLayers; l++)
		{
			for(int j = 0; j < sizes[l]; j++)
			{
				sum = 0;
				for(int g = 0; g < step.length; g++)
				{
					sum += step[g].biasGradients[l-1][j];
				}
				gSum.biasGradients[l-1][j] = sum;
			}
		}
		
		return gSum;
	}
	
	// a helper function to update the weights and biases
	private void update(Gradient[] step)
	{
		Gradient gSum = sumGradients(step);
		//System.out.println("GRADIENT SUMS:");
		//System.out.println(gSum.toString());
		
		// update weights
		// loop through each weight matrix
		for(int w = 0; w < weights.length; w++)
		{
			// loop through each row (a.k.a each layer)
			for(int j = 0; j < sizes[w+1]; j++)
			{
				// loop through each column (a.k.a each node)
				for(int k = 0; k < sizes[w]; k++)
				{
					double newWeight = weights[w][j][k] - (eta/miniBatchSize) * gSum.weightGradients[w][j][k];
					weights[w][j][k] = newWeight;
				}
			}
		}
		
		// update biases
		// loop through each layer
		for(int l = 1; l < numLayers; l++)
		{
			// loop through each node
			for(int j = 0; j < sizes[l]; j++)
			{
				biases[l-1][j] = biases[l-1][j] - (eta/miniBatchSize) * gSum.biasGradients[l-1][j];
			}
		}
	} 
	
    // a helper function to get the maximum value of an array. This is used to compare the 
    // expected vectors to the activation vectors of the final layer during training to
    // determine accuracy
    private int getMaxIndex(double[] arr)
    {
        double max = arr[0];
        int maxIndex = 0;
        for(int i = 1; i < arr.length; i++)
        {
            if(arr[i] > max)
            {
                max = arr[i];
                maxIndex = i;
            }
        }

        return maxIndex;
    }

	public void train(int numEpochs)
	{
		double[] y;
		Gradient[] step; // an array that holds the gradients of a mini batch
		// loop through each epoch
		for(int i = 0; i < numEpochs; i++)
		{
            // reset accuracy counts
            trainData.shuffleOrder();
            digitOccurences = new int[10];
            correctDigits = new int[10];
            accuracyCount = 0;
			
            // what happens in each miniBatch
			for(int j = 0; j < numMiniBatches; j++)
			{
				step = new Gradient[miniBatchSize]; 
				// loop through each training case in a miniBatch
				for(int k = 0; k < miniBatchSize; k++)
				{
					y = trainData.getCase().expected;
					feedForward("train");

                    // check for accuracy and update counters
                    if(getMaxIndex(y) == getMaxIndex(activations[numLayers-1]))
                    {
                        correctDigits[trainData.getCase().label]++;
                        accuracyCount++;
                    }
                    digitOccurences[trainData.getCase().label]++;
                    
					step[k] = backPropagate(y); 
					trainData.nextCase();
				}
				update(step);
			}

            // print out the accuracy statistics for the end of the epoch
            System.out.println("**********************************EPOCH " + (i+1) + "********************************************");
            for(int j = 0; j < 10; j++)
            {
                if(j == 5)
                    System.out.println();
                System.out.print(j + " = " + correctDigits[j] + "/" + digitOccurences[j]);
            }
            System.out.println("\n\nOverall Accuracy = " + accuracyCount + "/" + trainData.numCases + " = " + ((double)accuracyCount*100.0/trainData.numCases) + "%");

		}
	}
	
    // general method used for option 3 and 4 of the userMenu
    public void runData(String dataType, boolean silent)
    {
        double[] y;
        MNISTData dataSet = null;
        digitOccurences = new int[10];
        correctDigits = new int[10];
        accuracyCount = 0;

        if(dataType.equals("train"))
        {
            dataSet = trainData;
        }
        else if(dataType.equals("test"))
        {
            dataSet = testData;
        }

        for(int i = 0; i < dataSet.numCases; i++)
        {
            y = dataSet.getCase().expected;
            feedForward(dataType);
            int networkOutput = getMaxIndex(activations[numLayers-1]);
            // check for accuracy and update counters
            if(getMaxIndex(y) == networkOutput)
            {
                correctDigits[dataSet.getCase().label]++;
                accuracyCount++;
                dataSet.getCase().setCorrectClassification(true);
                dataSet.getCase().setNetworkOutput(networkOutput);
            }
            else
            {
                dataSet.getCase().setCorrectClassification(false);
            }
            dataSet.getCase().setNetworkOutput(networkOutput);
            digitOccurences[dataSet.getCase().label]++;
            dataSet.nextCase();
        }

        if(!silent)
        {
            // print out the accuracy statistics for the training dataset
            for(int j = 0; j < 10; j++)
            {
                if(j == 5)
                    System.out.println();
                System.out.print(j + " = " + correctDigits[j] + "/" + digitOccurences[j] + " ");
            }
            System.out.println("\n\nOverall Accuracy = " + accuracyCount + "/" + dataSet.numCases + " = " + ((double)accuracyCount*100.0/dataSet.numCases) + "%");
        }
    }

	public String toString() 
	{
		String result = "";
		result += "This network is a " + this.numLayers + " layer network with sizes: " + Arrays.toString(this.sizes) + "\n";
		for(int i = 0; i < weights.length; i++)
		{
			result += "\nWeights from layer " + i + " to " + (i+1) + "\n";
			for(int j = 0; j < weights[i].length; j++)
			{
				result += Arrays.toString(weights[i][j]) + "\n";
			}
			
			result += "\nBiases in layer " + (i+1) + ":\n";
			for(int j = 0; j < weights[i].length; j++)
			{
				result += biases[i][j] + "\n";
			}
		}
		
		result += "\nActivation values:\n";
		for(int i = 0; i < activations.length; i++)
		{
			result += Arrays.toString(activations[i]) + "\n";
		}
		
		return result;
		
	}
}


class MNISTData 
{

	DataCase[] dataList;
	int numCases;
	int currentCase;
    int[] indexOrder;
    String type; // "train" or "test"
	
	public MNISTData(int numCases, String type)
	{
        this.numCases = numCases;
        this.type = type;
		currentCase = 0;
		dataList = new DataCase[numCases];
        indexOrder = new int[numCases];

        shuffleOrder();
        if(type.equals("train"))
        {
             // initial shuffle of training data
        }
    }
	
	public void loadData(double[][] data, double[][] expected)
	{
		for(int i = 0; i < data.length; i++)
		{
			dataList[i] = new DataCase(data[i], expected[i], i);
		}
	}
	
    // uses Fisher-Yates algorithm to shuffle
    public void shuffleOrder()
    {
        
		for(int i = 0; i < numCases; i++)
		{
			indexOrder[i] = i;
		}

		Random rand = new Random();
		for(int i = indexOrder.length - 1; i > 0; i--)
		{
			int j = rand.nextInt(i + 1); // random index from 0-i
			// swap
			int temp = indexOrder[i];
			indexOrder[i] = indexOrder[j];
			indexOrder[j] = temp;
		}
    }

	public void nextCase()
	{
		if(currentCase == numCases-1)
			currentCase = 0; //loop back to the first case (it is the start of a new epoch)
		else
        {
			currentCase++;
        }
	}
	
	public DataCase getCase()
	{
		return dataList[indexOrder[currentCase]];
	}
	
}


// The Data Case class is used to access the label, MNISTData.expected, or MNISTData.data vectors for an individual 
// training or testing case. A DataCase object represents one singular training example from the data set
class DataCase 
{
	public final int label;
	public final double[] expected;
	public final double[] data;
    public final int caseNum;
    private boolean correctClassification;
    private int networkOutput;
	
	public DataCase(double[] data, double[] expected, int caseNum)
	{
		this.expected = expected;
		this.data = data;
        label = getLabel();
        this.caseNum = caseNum;
	}

    public boolean hasCorrectClassification()
    {
        return this.correctClassification;
    }

    public void setCorrectClassification(boolean accuracy)
    {
        this.correctClassification = accuracy;
    }

    public int getNetworkOutput()
    {
        return this.networkOutput;
    }

    public void setNetworkOutput(int value)
    {
        this.networkOutput = value;
    }

    // a helper function to turn a one-hot vector into the integer label
    private int getLabel()
    {
        for(int i = 0; i < 10; i++)
        {
            if(expected[i] == 1)
                return i;
        }
        return -1; //this should not happen
    }
}


// A Gradient object contains all of the calculated weight and bias gradients for the entire network for one training example.
class Gradient 
{
	
	public double[][][] weightGradients;
	public double[][] biasGradients;
	int numLayers;
	int[] sizes;
	
	public Gradient(int[] sizes, int numLayers)
	{
		this.sizes = sizes;
		this.numLayers = numLayers;
		
		// initialize and instantiate biasGradient matrix and weightGradient matrices
		// just like the activations matrix, it is a jagged array dependent on the network's dimensions.
		biasGradients = new double[numLayers-1][];
		weightGradients = new double[numLayers-1][][];
		
		for(int i = 0; i < numLayers-1; i++)
		{
			biasGradients[i] = new double[sizes[i+1]];
		}
		
		for(int i = 0; i < numLayers-1; i++)
		{
			weightGradients[i] = new double[sizes[i+1]][];
			for(int j = 0; j < sizes[i+1]; j++)
			{
				weightGradients[i][j] = new double[sizes[i]];
			}
		}
	}
	
	public String toString()
	{
		String result = "";
		for(int l = 0; l < numLayers-1; l++)
		{
			result += "\nGradientOfWeights: Layer " + (l+1) + "\n";
			for(int j = 0; j < weightGradients[l].length; j++)
			{
				result +=(Arrays.toString(weightGradients[l][j]));
				result += "\n";
			}
			
			result += "\nGradientOfBiases: Layer " + (l+1) + "\n";
			for(int j = 0; j < biasGradients[l].length; j++)
			{
				result += (Arrays.toString(biasGradients[l]));
				result += "\n";
			}
		}
		
		return result;
	}
}

// The DataLoader is designed using the Singleton design pattern, since there is only one
// DataLoader instance allowed. The instance is responsible for reading MNIST data or a 
// pre-trained network from a file and loading the current state to a file.
class DataLoader
{
    private String filename;
    public double[][][] weights;
    public double[][] biases;
    public double[][] trainingData;
    public double[][] trainingExpected;
    public double[][] testingData;
    public double[][] testingExpected;
    private static int numTrainingCases = 60000;
    private static int numTestingCases = 10000;
    private static DataLoader instance = new DataLoader();
    private DataLoader() 
    {
        // instantiate fields
        trainingData = new double[numTrainingCases][];
        trainingExpected = new double[numTrainingCases][];
        testingData = new double[numTestingCases][];
        testingExpected = new double[numTestingCases][];
    }

    // controls acccess to the Singleton
    public static DataLoader getInstance()
    {
        return instance;
    }

    // loads the data from "mnist_train.csv" or "mnist_test.csv" and saves it
    public void loadMNIST(String filename)
    {
        try (BufferedReader br = new BufferedReader(new FileReader("NN Data Files/" + filename)))
        {
            String line;
            int i = 0;
            int limit = filename.equals("mnist_train.csv") ? numTrainingCases : numTestingCases;
            while((line = br.readLine()) != null && i < limit)
            {

                String[] values = line.split(",");
                int label = Integer.parseInt(values[0]);

                // turn the label into a one-hot vector
                double[] expectedVector = new double[10];
                for(int j = 0; j < 10; j++)
                {
                    if (label == j)
                        expectedVector[j] = 1.0;
                    else
                        expectedVector[j] = 0.0;
                }

                // extract the pixel data
                double[] dataVector = new double[values.length - 1];
                for(int j = 1; j < values.length; j++)
                {
                    double scaledValue = Integer.parseInt(values[j])/255.0;
                    dataVector[j-1] = scaledValue;
                }

                // put inside data and expected matrices
                if(filename.equals("mnist_train.csv"))
                {
                    trainingData[i] = dataVector;
                    trainingExpected[i] = expectedVector;
                }
                else if(filename.equals("mnist_test.csv"))
                {
                    testingData[i] = dataVector;
                    testingExpected[i] = expectedVector;
                }  

                i++;
            }
        }
        catch (IOException e)
        {
            System.out.println("Error loading MNIST data: " + e.getMessage());
        }
    }

    public void loadNetwork(String filename)
    {
        try(BufferedReader br = new BufferedReader(new FileReader(filename)))
        {
            // read network dimensions
            String line = br.readLine();
            String[] sizeStrings = line.split(",");
            int[] sizes = new int[sizeStrings.length];
            for(int i = 0; i < sizes.length; i++)
            {
                sizes[i] = Integer.parseInt(sizeStrings[i]);
            }

            // instantiate weights and biases
            weights = new double[sizes.length-1][][];
            biases = new double[sizes.length-1][];

            for(int i = 0; i < sizes.length-1; i++)
            {
                biases[i] = new double[sizes[i+1]];
            }
            
            for(int i = 0; i < sizes.length-1; i++)
            {
                weights[i] = new double[sizes[i+1]][];
                for(int j = 0; j < sizes[i+1]; j++)
                {
                    weights[i][j] = new double[sizes[i]];
                }
		    }

            // read weights
            for(int l = 0; l < weights.length; l++)
            {
                for(int j = 0; j < weights[l].length; j++)
                {
                    line = br.readLine();
                    String[] values = line.split(",");
                    for(int k = 0; k < weights[l][j].length; k++)
                    {
                        weights[l][j][k] = Double.parseDouble(values[k]);
                    }
                }
                br.readLine();
            }

            // skip "-----"
            br.readLine();

            // read biases
            for(int l = 0; l < biases.length; l++)
            {
                line = br.readLine();
                String[] values = line.split(",");
                for(int k = 0; k < biases[l].length; k++)
                {
                    biases[l][k] = Double.parseDouble(values[k]);
                }
            }


        }
        catch (IOException e)
        {
            System.out.println("Error loading network from " + filename + ": "  + e.getMessage());
        }
    }

    public void saveNetwork(Network network, String filename)
    {
        try(BufferedWriter bw = new BufferedWriter(new FileWriter(filename)))
        {
            // save network dimensions
            for(int size : network.sizes)
            {
                bw.write(size + ",");
            }
            bw.newLine();

            // save weights
            for(int l = 0; l < network.weights.length; l++)
            {
                for(int j = 0; j < network.weights[l].length; j++)
                {
                    for(int k = 0; k < network.weights[l][j].length; k++)
                    {
                        bw.write(network.weights[l][j][k] + ",");
                    }
                    bw.newLine();
                }
                bw.newLine();
            }
            bw.write("-----\n"); // separater between weights and biases

            // save biases
            for(int l = 0; l < network.biases.length; l++)
            {
                for(int k = 0; k < network.biases[l].length; k++)
                {
                    bw.write(network.biases[l][k] + ",");
                }
                bw.newLine();
            }
            bw.write("-----\n");
            
        }
        catch (IOException e)
        {
            System.out.println("Error saving network to " + filename + ": " + e.getMessage());
        }
    }
}

// The UserMenu is designed using the Singleton design pattern, since there is only one
// UserMenu instance allowed. The instance is responsible for displaying menus and getting
// user input. It is also responsible for the ASCII art when displaying images
class UserMenu
{
    private static UserMenu instance = new UserMenu();
    private boolean dataLoaded; // used to decide if the user has done the first 2 options yet or not
    public int choice = 0; // keeps track of the menu option the user chooses
    private Scanner scanner = new Scanner(System.in);
    private String[] displayOptions = 
    {
        "[1] Train a network\n",
        "[2] Load a pre-trained network\n",
        "[3] Display network accuracy on TRAINING data\n",
        "[4] Display network accuracy on TESTING data\n",
        "[5] Run network on TESTING data showing images and labels\n",
        "[6] Display the misclassified TESTING images\n",
        "[7] Save the network state to a file\n",
        "[0] Exit\n"
    };

    // private constructor
    private UserMenu()
    {
        dataLoaded = false;
    }

    // public accessor to get instance
    public static UserMenu getInstance()
    {
        return instance;
    }

    public void displayASCII(double[][] image, int label, int caseNum, boolean correct, int output)
    {
        String chars = " .:-=+*#%@";


        System.out.print("Testing Case #" + caseNum + ":\tCorrect classification = " + label + "\tNetwork Output = " + output + "\t");
        if(correct)
            System.out.println("Correct.");
        else
            System.out.println("Incorrect.");
        for(int i = 0; i < image.length; i++)
        {
            for(int j = 0; j < image[i].length; j++)
            {
                double value = image[i][j];
                int charIndex = (int) (value * (chars.length()-1));
                System.out.print(chars.charAt(charIndex));
            }
            System.out.println();
        }
    }
    
    public void displayImages(MNISTData data, boolean incorrectOnly)
    {
        for(int i = 0; i < 10000; i++)
        {
            double[][] image = new double[28][28];
            double[] imageVector = data.getCase().data;

            for(int k = 0; k < 28; k++)
            {
                for(int j = 0; j < 28; j++)
                {
                    image[k][j] = imageVector[k*28+j];
                }
            }
            if(incorrectOnly)
            {
                if(data.getCase().hasCorrectClassification())
                {
                    data.nextCase();
                    continue;
                }
            }
            displayASCII(image, data.getCase().label, data.getCase().caseNum, data.getCase().hasCorrectClassification(), data.getCase().getNetworkOutput());
            System.out.print("\nPress 1 to continue, any other key to return to menu ");
            String input = scanner.nextLine();

            if(!input.equals("1"))
                break;
            
            data.nextCase();
        }
    }

    public void displayMenu()
    {
        String input;
        System.out.println("Please enter your selection:");

        if(!dataLoaded)
        {
            do
            {
                System.out.print(displayOptions[0] + displayOptions[1] + displayOptions[7]);
                input = scanner.nextLine();
            }
            while(choice < 0 || choice > 2); //only accept 0,1, or 2
            
            dataLoaded = true;
        }
        else
        {
            for(int i = 0; i < displayOptions.length; i++)
            {
                System.out.print(displayOptions[i]);
            }
            input = scanner.nextLine();
            
        }

        choice = Integer.parseInt(input);
    }

    public String promptFilename()
    {
        System.out.print("Enter the filename: ");
        return scanner.nextLine();
    }
}