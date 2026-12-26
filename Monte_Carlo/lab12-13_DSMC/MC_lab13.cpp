using namespace std;
#include "DSMC_2D.cpp"

int main() {

    // DSMC_2D ob_left;
    // ob_left.read("input_left.txt");                          // wczytujemy dane zpliku wejściowego
    // ob_left.init();                                          // automatyczna inicjalizacja położeń i prędkości
    // ob_left.write_position_velocity("rv_left.dat");          // zapis położeń i prędkości końcowych do pliku
    

    // DSMC_2D ob_right;
    // ob_right.read("input_left.txt");                        // wczytujemy dane zpliku wejściowego
    // ob_right.init();                                         // automatyczna inicjalizacja położeń i prędkości
    // ob_right.write_position_velocity("rv_right.dat");        // zapis położeń i prędkości końcowych do pliku


    DSMC_2D ob;

    cout << "Wczytywanie danych wejściowych" << endl;
    ob.read("input_left.txt");
    ob.init();
    ob.nthreads = 8;
    ob.icol = 1;
    cout << "Rozpoczęcie symulacji DSMC..." << endl;
    ob.evolution(0.0, 2000);


    return 0;
}