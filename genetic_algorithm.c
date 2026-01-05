#include "stdio.h"
#include <math.h>
#include "stdlib.h"
#include <omp.h>
#include <string.h>
const int SPACE_RES = 100;
const int NUM_GAUSSIANS = 24;
const int SEED = 43;
const int GENS = 1000;
const int POPULATION = 500;
const float p_cross = 0.7;
const float p_mutation = 0.05;

struct Gaussian{
    float ux;
    float uy;
    float sx;
    float sy;
    float z;
};

void gen_span(float* x, int step){
    if(x){
        for(int i = 0; i < SPACE_RES; i++){
            x[i] = ((float)i - SPACE_RES*0.5)/(float)SPACE_RES * step;
        }
    }
}

void save_to_file(float* x, float* y,float** F, char* filename){
    FILE *out = fopen(filename,"w");
    if(out && F){
        fprintf(out,"x,y,F\n");
        for(int i = 0; i < SPACE_RES; i++){
            for(int j = 0; j < SPACE_RES; j++){
                fprintf(out,"%f,%f,%f\n",x[i],y[j],F[i][j]);
            }
        }
    }
}

void calc_at_span_2D(float* x, float* y,float** F){
    if(F && x && y){
        for(int i = 0; i < SPACE_RES; i++){
            for(int j = 0; j < SPACE_RES; j++){
                F[i][j] = 10.0* cos(x[i]/10.5) + 15.0 * sin(y[j]/18) + 6*sin((x[i]+y[j])/12.0);
                //printf("%d\t%d\t%f\n",i,j,F[i][j]);
                //next step: plot this bish
            }
        }
    }
}

float Gauss(float x, float y, struct Gaussian G){
    return G.z * exp(-((pow(x-G.ux,2)/(2.0*pow(G.sx,2)))+(pow(y-G.uy,2)/(2.0*pow(G.sy,2)))));
}

void find_Fhat(float* x, float* y, struct Gaussian* G, float** Fhat){
    if(Fhat && x && y && G){
        for(int i = 0; i < SPACE_RES; i++){
            for(int j = 0; j < SPACE_RES; j++){
                Fhat[i][j] = 0;
                for(int k = 0; k < NUM_GAUSSIANS; k++){
                    Fhat[i][j] += Gauss(x[i],y[j],G[k]);
                }
                //printf("%d\t%d\t%f\n",i,j,F[i][j]);
                //next step: plot this bish
            }
        }
    }
}

float calculate_loss(float** F, float** Fhat){
    float loss = 0;
    for(int i = 0; i < SPACE_RES; i++){
        for(int j = 0; j < SPACE_RES; j++){
            loss += pow(F[i][j]-Fhat[i][j],2);
        }
    }
    return loss;
}

static inline void swap_float(float *a, float *b) {
    float tmp = *a;
    *a = *b;
    *b = tmp;
}

static inline void swap_int(int *a, int *b) {
    int tmp = *a;
    *a = *b;
    *b = tmp;
}


int partition(float *arr, int *idx, int low, int high) {
    float pivot = arr[high];
    int i = low - 1;

    for (int j = low; j < high; j++) {
        if (arr[j] <= pivot) {
            i++;
            swap_float(&arr[i], &arr[j]);
            swap_int(&idx[i], &idx[j]);
        }
    }

    swap_float(&arr[i + 1], &arr[high]);
    swap_int(&idx[i + 1], &idx[high]);

    return i + 1;
}


void quicksort(float* arr, int* idx, int low, int high){
    if (low < high) {
        int p = partition(arr, idx, low, high);
        quicksort(arr, idx, low, p - 1);
        quicksort(arr, idx, p + 1, high);
    }
}

float sample_probability(){
    return (float)rand()/(float)RAND_MAX;
}

void cross_genes(struct Gaussian** G_half, struct Gaussian** G,int idx1,int idx2,int p_population){
    //make two arrays to store each one of the parent's data
    float arr1[5][NUM_GAUSSIANS];
    float arr2[5][NUM_GAUSSIANS];

    struct Gaussian* parent1 = G_half[idx1];
    struct Gaussian* parent2 = G_half[idx2];

    for(int i = 0; i < NUM_GAUSSIANS; i++){
        arr1[0][i] = parent1[i].sx;   arr2[0][i] = parent2[i].sx;
        arr1[1][i] = parent1[i].sy;   arr2[1][i] = parent2[i].sy;
        arr1[2][i] = parent1[i].ux;   arr2[2][i] = parent2[i].ux;
        arr1[3][i] = parent1[i].uy;   arr2[3][i] = parent2[i].uy;
        arr1[4][i] = parent1[i].z;    arr2[4][i] = parent2[i].z;
    }
    float child_arr1[5][NUM_GAUSSIANS];
    float child_arr2[5][NUM_GAUSSIANS];
    //Now everything is stored in arrays
    int cut = rand()%NUM_GAUSSIANS;
    for(int i = 0; i < 5; i++){
        //get a random cutoff point
        for(int j = 0; j < cut;j++){
            child_arr1[i][j] = arr1[i][j];
            child_arr2[i][j] = arr2[i][j];
        }
        for(int j = cut; j < NUM_GAUSSIANS; j++){
            child_arr1[i][j] = arr2[i][j];
            child_arr2[i][j] = arr1[i][j];
        }
        
    }
    //now write back to the G array
    for(int i = 0; i < NUM_GAUSSIANS; i++){
        G[idx1][i].sx = child_arr1[0][i];   G[p_population+idx1][i].sx = child_arr2[0][i];
        G[idx1][i].sy = child_arr1[1][i];   G[p_population+idx1][i].sy = child_arr2[1][i];
        G[idx1][i].ux = child_arr1[2][i];   G[p_population+idx1][i].ux = child_arr2[2][i];
        G[idx1][i].uy = child_arr1[3][i];   G[p_population+idx1][i].uy = child_arr2[3][i];
        G[idx1][i].z = child_arr1[4][i];    G[p_population+idx1][i].z = child_arr2[4][i];
    }
}

int main(){
    srand(SEED);
    //Make the x and y spans from -step/2 to step/2
    float *x = malloc(SPACE_RES*sizeof(float));
    float *y = malloc(SPACE_RES*sizeof(float));
    int step = 200;
    gen_span(x,step);
    gen_span(y,step);

    //Calculate the function at the [x,y] coordinates & save
    float **F = malloc(SPACE_RES*sizeof(float*));
    for(int i = 0; i < SPACE_RES; i++){
        F[i] = malloc(SPACE_RES*sizeof(float));
    }
    calc_at_span_2D(x,y,F);
    char* filename1 = "results/original.txt";
    save_to_file(x,y,F,filename1);

    //Initialize the Gaussians
    struct Gaussian** G = malloc(POPULATION*sizeof(struct Gaussian*));
    for(int i = 0; i < POPULATION; i++){
        G[i] = malloc(NUM_GAUSSIANS*sizeof(struct Gaussian));
    }
    for(int i = 0; i < POPULATION; i++){
        for(int j = 0; j < NUM_GAUSSIANS; j++){
            G[i][j].ux = (float) rand() / (float) RAND_MAX * 50;
            printf("%f\n",G[i][j].ux);
            G[i][j].uy = (((float) rand() / (float) RAND_MAX) - 0.5) * 100;
            printf("%f\n",G[i][j].uy);
            G[i][j].z = ((float) rand() / (float) RAND_MAX - 0.5) * 16;
            printf("%f\n",G[i][j].z);
            G[i][j].sx = (float) rand() / (float) RAND_MAX * 10;
            printf("%f\n",G[i][j].sx);
            G[i][j].sy = (float) rand() / (float) RAND_MAX * 10;
            printf("%f\n",G[i][j].sy);
        }
    }
    


    for(int gen = 0; gen < GENS; gen++){
        float* Loss = malloc(POPULATION*sizeof(float));
        #pragma omp parallel for
        for(int n = 0; n < POPULATION; n++){

            //find the Fhat for this population
            float **Fhat = malloc(SPACE_RES*sizeof(float*));
            for(int i = 0; i < SPACE_RES; i++){
                Fhat[i] = malloc(SPACE_RES*sizeof(float));
            }
            find_Fhat(x,y,G[n],Fhat);

            //calculate the loss of this Fhat
            Loss[n] = calculate_loss(F,Fhat);
            //free the Fhat
            for(int i = 0; i < SPACE_RES; i++){
                free(Fhat[i]);
            }
            free(Fhat);
        }
        
        //Sort and get indexes of each loss
        int idx[POPULATION];
        for (int i = 0; i < POPULATION; i++) {
            idx[i] = i;
        }
        quicksort(Loss,idx,0,POPULATION-1);
        // for (int i = 0; i < POPULATION; i++) {
        //     printf("%f (original index %d)\n", Loss[i], idx[i]);
        // }
        printf("Min loss: %f\n",Loss[0]);

        float **Fhat = malloc(SPACE_RES*sizeof(float*));
        for(int i = 0; i < SPACE_RES; i++){
            Fhat[i] = malloc(SPACE_RES*sizeof(float));
        }
        find_Fhat(x,y,G[idx[0]],Fhat);

        char filename2[50];
        sprintf(filename2,"results/hat_%d.txt",gen);
        save_to_file(x,y,Fhat,filename2);

        for(int i = 0; i < SPACE_RES; i++){
                free(Fhat[i]);
            }
        free(Fhat);

        //Make a copy of population G at G_cpy
        struct Gaussian** G_cpy = malloc(POPULATION*sizeof(struct Gaussian*));
        for(int i = 0; i < POPULATION; i++){
            G_cpy[i] = malloc(NUM_GAUSSIANS*sizeof(struct Gaussian));
            memcpy(G_cpy[i],G[i],NUM_GAUSSIANS*sizeof(struct Gaussian));
        }
        
        //Sort population G based on loss
        for(int i = 0; i < POPULATION; i++){
            G[i] = G_cpy[idx[i]];
        }
        for(int i = 0; i < POPULATION; i++){
            memcpy(G_cpy[i],G[i],NUM_GAUSSIANS*sizeof(struct Gaussian));
        }

        //Now G is a sorted array based on loss and we truncate the half of it that has the biggest loss
        int parent_population = (int) ((float)POPULATION/2.0);
        struct Gaussian** G_half = malloc(parent_population*sizeof(struct Gaussian*));
        for(int i = 0; i < parent_population; i++){
            G_half[i] = G_cpy[i];
        }        
        
        //Now we need to start the process of crossover
        #pragma omp parallel for
        for(int i = 0; i < parent_population; i++){
            int idx1 = i;
            int idx2 = rand()%parent_population;
            if(sample_probability()<0.7){
                cross_genes(G_half,G,idx1,idx2,parent_population);
            }
            else{
                memcpy(G[parent_population + i],G_cpy[idx2],NUM_GAUSSIANS * sizeof(struct Gaussian));
            }
        }

        free(G_cpy);
        free(G_half);
        //Now we need to start the process of mutation
        float w = 5.0/(0.005*gen+1);
        #pragma omp parallel for
        for(int i = 0; i < POPULATION; i++){
            for(int j = 0; j < NUM_GAUSSIANS; j++){
                if(sample_probability() < 0.05){
                    float b = w*((float)rand()/(float)RAND_MAX - 0.5);
                    if(G[i][j].sx + b < 100.0 && G[i][j].sx + b > -100.0)
                        G[i][j].sx += b;
                }
                if(sample_probability() < 0.05){
                    float b = w*((float)rand()/(float)RAND_MAX - 0.5);
                    if(G[i][j].sy + b < 100.0 && G[i][j].sy + b > -100.0)
                        G[i][j].sy += b;
                }
                if(sample_probability() < 0.05)
                    G[i][j].ux += w*((float)rand()/(float)RAND_MAX - 0.5);
                if(sample_probability() < 0.05)
                    G[i][j].uy += w*((float)rand()/(float)RAND_MAX - 0.5);
                if(sample_probability() < 0.05)
                    G[i][j].z += w*((float)rand()/(float)RAND_MAX - 0.5);
                
            }
            
        }
        free(Loss);

    }

    
    for(int i = 0; i < POPULATION; i++){
        free(G[i]);
    }
    free(G);
    
    for(int i = 0; i < SPACE_RES; i++){
        free(F[i]);
    }
    free(F);

    free(x);
    free(y);
}



