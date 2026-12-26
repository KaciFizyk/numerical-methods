#define _USE_MATH_DEFINES
#include <iostream>
#include <vector>
#include <cmath>
#include <fstream>
#include <random>
#include <iomanip>
#include <algorithm>

using namespace std;

// parametry
const double R0 = 1.315, R1 = 1.70, R2 = 2.00;
const double De = 6.325, S = 1.29, lambda_p = 1.5;
const double delta = 0.80469, a0 = 0.011304, c0 = 19.0, d0 = 2.5;

struct Atom {
    double r, phi, theta;
    double x, y, z;
};

void write_polygons_from_atoms(double rmax, int n, vector<vector<double>> atom, const char * plik);

void update_cartesian(Atom &a) {
    a.x = a.r * sin(a.theta) * cos(a.phi);
    a.y = a.r * sin(a.theta) * sin(a.phi);
    a.z = a.r * cos(a.theta);
}

double get_dist(const Atom &a, const Atom &b) {
    return sqrt(pow(a.x - b.x, 2) + pow(a.y - b.y, 2) + pow(a.z - b.z, 2));
}

double f_cut(double r) {
    if (r <= R1) return 1.0;
    if (r > R2) return 0.0;
    return 0.5 * (1.0 + cos(((r - R1) / (R2 - R1)) * M_PI));
}

double V_R(double r) {
    return (De / (S - 1.0)) * exp(-sqrt(2.0*S)*lambda_p * (r - R0));
}

double V_A(double r) {
    return (De*S / (S - 1.0)) * exp(-sqrt(2.0/S)*lambda_p * (r - R0));
}

double g_func(double cos_theta) {
    return a0 * (1.0 + (pow(c0, 2) / pow(d0, 2)) - (pow(c0, 2) / (pow(d0, 2) + pow(1.0 + cos_theta, 2))));
}

// Bij
double calculate_Bij(int i, int j, const vector<Atom> &atoms, bool use_penalty) {
    double zeta_ij = 0;
    for (int k = 0; k < atoms.size(); k++) {
        if (k == i || k == j) continue;
        double r_ik = get_dist(atoms[i], atoms[k]);
        double f_ik = f_cut(r_ik);
        if (f_ik > 0) {
            double r_ij = get_dist(atoms[i], atoms[j]);
            // cos theta_ijk = (rij * rik) / (|rij|*|rik|)
            double cos_theta = ((atoms[j].x - atoms[i].x) * (atoms[k].x - atoms[i].x) +
                                (atoms[j].y - atoms[i].y) * (atoms[k].y - atoms[i].y) +
                                (atoms[j].z - atoms[i].z) * (atoms[k].z - atoms[i].z)) / (r_ij * r_ik);
            
            // Zadanie 4: Kara 
            if (use_penalty && cos_theta > 0) {
                zeta_ij += 10.0; 
            } else {
                zeta_ij += f_ik * g_func(cos_theta);
            }
        }
    }
    return pow(1.0 + zeta_ij, -delta);
}

// V i
double calculate_Vi(int i, const vector<Atom> &atoms, bool use_penalty) {
    double Vi = 0;
    for (int j = 0; j < atoms.size(); j++) {
        if (i == j) continue;
        double rij = get_dist(atoms[i], atoms[j]);
        double f_ij = f_cut(rij);
        if (f_ij > 0) {
            double Bij = calculate_Bij(i, j, atoms, use_penalty);
            double Bji = calculate_Bij(j, i, atoms, use_penalty);
            double B_avg = (Bij + Bji) / 2.0;
            Vi += f_ij * (V_R(rij) - B_avg * V_A(rij));
        }
    }
    return Vi;
}

// V total
double calculate_Vtot(const vector<Atom> &atoms, bool use_penalty) {
    double Vtot = 0;
    for (int i = 0; i < atoms.size(); i++) {
        Vtot += 0.5 * calculate_Vi(i, atoms, use_penalty);
    }
    return Vtot;
}

// PCF
void save_pcf(const vector<Atom> &atoms, int M, string filename) {
    vector<double> pcf(M, 0.0);
    double r_sr = 0;

    for (const auto &a : atoms) r_sr += a.r / atoms.size();
    double r_max = 2.5 * r_sr;
    double dr = r_max / M;
    double Omega = 4.0 * M_PI * pow(r_sr, 2);

    for (int i = 0; i < atoms.size(); i++) {
        for (int j = i + 1; j < atoms.size(); j++) {
            double r = get_dist(atoms[i], atoms[j]);
            int m = floor(r / dr);
            if (m < M) {
                pcf[m] += (2.0 * Omega) / (pow(atoms.size(), 2) * 2.0 * M_PI * r * dr);
            }
        }
    }

    ofstream file(filename);
    for (int m = 0; m < M; m++) {
        file << (m + 0.5) * dr << " " << pcf[m] << endl;
    }
}

double run_simulation(int n, mt19937 &gen) {
    cout << "Rozpoczynam symulacje dla n = " << n << endl;

    int it_max = 1e5;
    double beta_min = 1.0, beta_max = 200.0, p = 2.0;
    double wr = 1e-4, wphi = 0.05, wtheta = 0.05, Wall = 1e-4;
    bool use_penalty = true;

    vector<Atom> atoms(n);
    uniform_real_distribution<double> dist_u(0, 1);

    // Inicjalizacja losowa na sferze r = 2.5
    for (int i = 0; i < n; i++) {
        atoms[i].r = 2.5;
        atoms[i].phi = dist_u(gen) * 2.0 * M_PI;
        atoms[i].theta = dist_u(gen) * M_PI;
        update_cartesian(atoms[i]);
    }

    string log_name = "energy_n" + to_string(n) + ".dat";
    ofstream energy_log(log_name);

    for (int it = 1; it <= it_max; it++) {
        double beta = beta_min + pow((double)it / it_max, p) * (beta_max - beta_min);

        for (int i = 0; i < n; i++) {
            double V_old = calculate_Vi(i, atoms, use_penalty);
            Atom old_pos = atoms[i];

            atoms[i].r += atoms[i].r * (2.0 * dist_u(gen) - 1.0) * wr;
            atoms[i].phi += (2.0 * dist_u(gen) - 1.0) * wphi;
            atoms[i].theta += (2.0 * dist_u(gen) - 1.0) * wtheta;

            if (atoms[i].phi < 0) atoms[i].phi += 2.0 * M_PI;
            if (atoms[i].phi > 2.0 * M_PI) atoms[i].phi -= 2.0 * M_PI;
            if (atoms[i].theta < 0 || atoms[i].theta > M_PI) atoms[i] = old_pos;

            update_cartesian(atoms[i]);
            double V_new = calculate_Vi(i, atoms, use_penalty);

            if (dist_u(gen) > exp(-beta * (V_new - V_old))) atoms[i] = old_pos;
        }

        double E_old = calculate_Vtot(atoms, use_penalty);
        vector<Atom> old_atoms = atoms;
        double w = 1.0 + Wall * (2.0 * dist_u(gen) - 1.0);
        for (int i = 0; i < n; i++) {
            atoms[i].r *= w;
            update_cartesian(atoms[i]);
        }
        double E_new = calculate_Vtot(atoms, use_penalty);
        if (dist_u(gen) > exp(-beta * (E_new - E_old))) atoms = old_atoms;

        if (it % 1000 == 0) energy_log << it << " " << calculate_Vtot(atoms, use_penalty) << endl;
    }

    double final_Vtot = calculate_Vtot(atoms, use_penalty);

    ofstream pos_file("final_pos_n" + to_string(n) + ".dat");
    for (const auto &a : atoms) pos_file << a.x << " " << a.y << " " << a.z << endl;

    return final_Vtot;
}


int main() {
    // test poprawności dla c60
    vector<Atom> c60(60);
    ifstream pos_file("atoms_positions_c60.dat");

    for (int i = 0; i < 60; i++) {
        pos_file >> c60[i].x >> c60[i].y >> c60[i].z;
        c60[i].r = sqrt(pow(c60[i].x, 2) + pow(c60[i].y, 2) + pow(c60[i].z, 2));
        c60[i].theta = acos(c60[i].z / c60[i].r);
        c60[i].phi = atan2(c60[i].y, c60[i].x);
    }

    cout << "V_tot = " << calculate_Vtot(c60, false) << endl;
    cout << "V_tot oczekiwane = -421.6 eV" << endl;
    

    // Symulowane wyżarzanie
    int n = 60;
    int it_max = 1e5;
    double beta_min = 1.0, beta_max = 200.0, p = 5.0;
    double wr = 1e-4, wphi = 0.05, wtheta = 0.5, Wall = 1e-4;
    bool use_penalty = true;

    vector<Atom> atoms(n);
    mt19937 gen(42);
    uniform_real_distribution<double> dist_u(0, 1);

    // Inicjalizacja losowa
    for (int i = 0; i < n; i++) {
        atoms[i].r = 2.5;
        atoms[i].phi = dist_u(gen) * 2.0 * M_PI;
        atoms[i].theta = dist_u(gen) * M_PI;
        update_cartesian(atoms[i]);
    }

    ofstream energy_log("energy.dat");

    for (int it = 1; it <= it_max; it++) {
        double beta = beta_min + pow((double)it / it_max, p) * (beta_max-beta_min);

        for (int i = 0; i < n; i++) {
            double V_old = calculate_Vi(i, atoms, use_penalty);
            Atom old_pos = atoms[i];

            double u1 = dist_u(gen);
            double u2 = dist_u(gen);
            double u3 = dist_u(gen);

            atoms[i].r += atoms[i].r * (2.0*u1 - 1.0) * wr;
            atoms[i].phi += atoms[i].phi * (2.0*u2- 1.0) * wphi;
            atoms[i].theta += atoms[i].theta * (2.0*u3 - 1.0) * wtheta;
            
            if (atoms[i].phi < 0) atoms[i].phi += 2.0 * M_PI;
            if (atoms[i].phi > 2.0 * M_PI) atoms[i].phi -= 2.0 * M_PI;
            if (atoms[i].theta < 0) atoms[i].theta = old_pos.theta;
            if (atoms[i].theta > M_PI) atoms[i].theta = old_pos.theta;

            update_cartesian(atoms[i]);
            double V_new = calculate_Vi(i, atoms, use_penalty);

            double p_acc = min(1.0, exp(-beta * (V_new-V_old)));
            double u4 = dist_u(gen);
            if (u4 > p_acc) {
                atoms[i] = old_pos;
            }
        }

        double E_tot_old = calculate_Vtot(atoms, use_penalty);
        vector<Atom> old_atoms = atoms;
        double w = 1.0 + Wall * (2.0 * dist_u(gen) - 1.0);
        for (int i = 0; i < n; i++) {
            atoms[i].r = atoms[i].r * w;
            update_cartesian(atoms[i]);
        }

        double E_tot_new = calculate_Vtot(atoms, use_penalty);

        double p_acc_glob = min(1.0, exp(-beta * (E_tot_new - E_tot_old)));
        if (dist_u(gen) > p_acc_glob) {
            atoms = old_atoms;
        }

        if (it % 100 == 0) {
            double current_V_tot = calculate_Vtot(atoms, use_penalty);
            double sum_r = 0;
            for (int i = 0; i < n; i++) {
                sum_r += atoms[i].r;
            }
            double R_sr = sum_r / n;


            energy_log << it << " " << current_V_tot << " " << beta << " " << R_sr << endl;

            if (it % 5000 == 0) cout << "Iteracja: " << it << " V: " << current_V_tot << endl;
        }
    }

    save_pcf(atoms, 100, "pcf_final.dat");
    

    vector<vector<double>> atom_coords(n, vector<double>(3));
    for(int i=0; i<n; i++) {
        atom_coords[i][0] = atoms[i].x;
        atom_coords[i][1] = atoms[i].y;
        atom_coords[i][2] = atoms[i].z;
    }
    write_polygons_from_atoms(1.7, n, atom_coords, "fulleren.poly");


    ofstream final_pos_file("final_positions.dat");
    for (int i = 0; i < n; i++) {
        final_pos_file << atoms[i].x << " " << atoms[i].y << " " << atoms[i].z << endl;
    }
    final_pos_file.close();


    // Pętla po n
    // mt19937 gen(42);
    // ofstream summary("results_summary.dat");
    // summary << "n\tVtot[eV]\tEb[eV/atom]" << endl;

    // for (int n = 30; n <= 40; n++) {
    //     double Vtot = run_simulation(n, gen);
    //     double Eb = Vtot / n;

    //     summary << n << "\t" << fixed << setprecision(4) << Vtot << "\t" << Eb << endl;
    //     cout << "N=" << n << " Eb=" << Eb << " eV/atom" << endl;
    //     cout << "-----------------------------------" << endl;
    // }

    // summary.close();



    return 0;
}