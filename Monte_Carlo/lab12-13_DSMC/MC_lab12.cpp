using namespace std;
#include "DSMC_2D.cpp"

int main() {
    
    DSMC_2D ob;
    
    cout << "Wczytywanie danych wejściowych" << endl;
    ob.read ("input_lab12_zad1.txt");                           // wczytujemy dane zpliku wejściowego
    ob.init ();                                                 // automatyczna inicjalizacja położeń i prędkości
    ob.write_position_velocity ("rv_zad3_krok_2000_r5.dat");                      // zapis ustawień początkowych
    ob.nthreads = 8;                                            // obliczenia na jednym rdzeniu
    ob.icol = 1;                                                // cząstki zderzają się
    cout << "Rozpoczęcie symulacji DSMC..." << endl;
    ob.evolution (0.0 ,2000);                                    // wykonujemy 2 tysięcy kroków ( tmax - nieznany )
    ob.hist_velocity_all ("hist_zad3_krok_2000_r5.dat" ,5.0 ,50);                // zapis histogramu prędkosci do pliku
    ob.write_position_velocity ("rv_zad3_krok_2000_r5.dat");                      // zapis położeń i prędkości końcowych do pliku
    
    return 0;
}