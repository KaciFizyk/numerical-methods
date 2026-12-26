#include "photon_diffusion.cpp"
#include <iostream>
#include <fstream>

using namespace std;

int main() {
    PHOTON_DIFFUSION_2D ob;

    ob.nlayers = 3;
    ob.xmax = 0.2;

    ob.x_source = 0.1;
    ob.dx_source = 0.0;

    ob.x_detect = 0.15;
    ob.dx_detect = 0.01;

    ob.nx = 100;
    ob.ny = 100;

    // warstwa 1
    ob.layers_data[1][0] = 1.0;
    ob.layers_data[1][1] = 10.0;
    ob.layers_data[1][2] = 0.02;
    ob.layers_data[1][3] = 0.75;
    ob.layers_data[1][4] = 1.0;

    // warstwa 2
    ob.layers_data[2][0] = 1.0;
    ob.layers_data[2][1] = 10.0;
    ob.layers_data[2][2] = 0.02;
    ob.layers_data[2][3] = 0.075;
    ob.layers_data[2][4] = 1.5;

    // warstwa 3
    ob.layers_data[3][0] = 10.0;
    ob.layers_data[3][1] = 90.0;
    ob.layers_data[3][2] = 0.02;
    ob.layers_data[3][3] = 0.95;
    ob.layers_data[3][4] = 1.0;

    // kierunek początkowy
    ob.rx0 = 0.8;
    ob.ry0 = 0.6;

    ob.init();

    // symulacja
    int N = 200000;
    for(int k = 0; k < N; k++){
        ob.single_path();
    }

    // test A R T 
    double A = 0, R = 0, T = 0;

    for (int i = 0; i <= ob.nx; i++) {
        R += ob.reflectance[i];
        T += ob.transmittance[i];
        for (int j = 0; j <= ob.ny; j++) {
            A += ob.absorption[i][j];
        }
    }
    cout << "A = " << A / N << endl;
    cout << "R = " << R / N << endl;
    cout << "T = " << T / N << endl;
    cout << "Suma = " << (A + R + T) / N << endl;

    // zapis absorpcji
    ofstream plik("zad2a_abs.dat");

    for (int i = 0; i <= ob.nx; i++) {
        for (int j = 0; j <= ob.ny; j++) {
            plik << i << " "
                 << j << " "
                 << ob.absorption[i][j] << "\n";
        }
        plik << "\n";
    }

    plik.close();

    return 0;
}