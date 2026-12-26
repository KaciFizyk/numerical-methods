#include <iostream>
#include <vector>
#include <random>
#include <fstream>

using namespace std;

int main(){

    double D = 1.0;
    double dt = 0.1;
    double tmax = 100.0;
    int Nsteps = tmax / dt;

    int N = 100000;

    vector<double> x(N, 0.0), y(N, 0.0);
    double sigma = sqrt(2*D*dt);

    // generator losowy
    random_device rd;
    mt19937 gen(rd());
    normal_distribution<double> dist(0.0, sigma);

    ofstream file("wyniki_lab6_zad1_100000.txt");

    // ewolucja czasowa
    for(int t=1; t<=Nsteps; t++){

        // zmiana położenia każdej z N cząstek
        for(int i=0; i<N; i++){
            double dx = dist(gen);
            double dy = dist(gen);

            x[i] += dx;
            y[i] += dy;
        }

        // liczenie średnich
        double mean_x = 0, mean_y = 0;
        double mean_x2 = 0, mean_y2 = 0, mean_xy = 0;

        for(int i=0; i<N; i++){
            mean_x += x[i];
            mean_y += y[i];
            mean_x2 += x[i]*x[i];
            mean_y2 += y[i]*y[i];
            mean_xy += x[i]*y[i];
        }

        mean_x /= N;
        mean_y /= N;
        mean_x2 /= N;
        mean_y2 /= N;
        mean_xy /= N;

        double time = t*dt;

        double Dxx = (mean_x2 - mean_x*mean_x) / (2*time);
        double Dyy = (mean_y2 - mean_y*mean_y) / (2*time);
        double Dxy = (mean_xy - mean_x*mean_y) / (2*time);

        file << time << " " << Dxx << " " << Dyy << " " << Dxy << endl;
    }

    file.close();

    return 0;
}