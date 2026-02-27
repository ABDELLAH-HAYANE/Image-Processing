#include "ocv_utils.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <iostream>
#include <string>

using namespace cv;
using namespace std;


///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

// ============================================================
// Distance au carré entre deux pixels (Vec3f)
// ============================================================
double distanceCarree(const Vec3f& a, const Vec3f& b)
{
    Vec3f diff = a - b;
    return diff.dot(diff); // diff.dot(diff) est équivalent à diff.x*diff.x + diff.y*diff.y + diff.z*diff.z
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

// ============================================================
// Initialisation aléatoire des centres
// ============================================================
vector<Vec3f> initialiserCentres(const Mat& image, int k)
{
    vector<Vec3f> centres;
    for(int i = 0; i < k; i++)
    {
        int r = rand() % image.rows; // rand() % image.rows génère un entier aléatoire entre 0 et image.rows - 1
        int c = rand() % image.cols; // rand() % image.cols génère un entier aléatoire entre 0 et image.cols - 1
        centres.push_back(image.at<Vec3f>(r,c)); // image.at<Vec3f>(r,c) accède au pixel à la ligne r et à la colonne c, et le stocke dans le vecteur centres
    }
    return centres;
}


///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

// ============================================================


// La fonction K-means manuel


// ============================================================
double kmeansManuel(const Mat& image, int k, Mat& labels, vector<Vec3f>& centres)
{
    centres = initialiserCentres(image, k); // initialiser les centres de manière aléatoire à partir de l'image
    labels = Mat::zeros(image.size(), CV_32S); // labels est une matrice pour stocker les indices des clusters, initialisée à zéro et de type entier 32 bits signé (CV_32S)
    int maxIterations = 100;// nombre maximum d'itérations pour la convergence du k-means

    for(int iter = 0; iter < maxIterations; iter++)
    {
        for(int i = 0; i < image.rows; i++)
            for(int j = 0; j < image.cols; j++)
            {
                Vec3f pixel = image.at<Vec3f>(i,j); // accéder au pixel à la ligne i et à la colonne j, et le stocker dans la variable pixel
                double minDist = DBL_MAX; // initialiser la distance minimale à la plus grande valeur possible pour un double (DBL_MAX)
                int meilleurCluster = 0; // variable pour stocker l'indice du cluster le plus proche du pixel actuel
                for(int c = 0; c < k; c++) // boucle pour trouver le cluster le plus proche du pixel actuel
                {
                    double d = distanceCarree(pixel, centres[static_cast<size_t>(c)]); // calculer la distance au carré entre le pixel actuel et le centre du cluster c
                    if(d < minDist) { minDist = d; meilleurCluster = c; } // si la distance calculée est inférieure à la distance minimale actuelle, mettre à jour la distance minimale et l'indice du meilleur cluster
                }
                labels.at<int>(i,j) = meilleurCluster; // assigner l'indice du cluster le plus proche au pixel actuel dans la matrice labels
            }
        
        // Mise à jour des centres
    
        vector<Vec3f> somme(static_cast<size_t>(k), Vec3f(0,0,0)); // vecteur pour stocker la somme des pixels appartenant à chaque cluster, initialisé à zéro
        vector<int> compteur(static_cast<size_t>(k), 0); // vecteur pour compter le nombre de pixels appartenant à chaque cluster, initialisé à zéro
        for(int i = 0; i < image.rows; i++)
            for(int j = 0; j < image.cols; j++)
            {
                int cluster = labels.at<int>(i,j); // accéder à l'indice du cluster auquel appartient le pixel actuel à partir de la matrice labels
                somme[static_cast<size_t>(cluster)] += image.at<Vec3f>(i,j); // ajouter la valeur du pixel actuel au total de la somme pour le cluster correspondant
                compteur[static_cast<size_t>(cluster)]++; // incrémenter le compteur pour le cluster correspondant
            }
        for(int c = 0; c < k; c++)
            if(compteur[static_cast<size_t>(c)] > 0) // vérifier que le compteur pour le cluster c est supérieur à zéro pour éviter la division par zéro
                centres[static_cast<size_t>(c)] = somme[static_cast<size_t>(c)] / compteur[static_cast<size_t>(c)];  // mettre à jour le centre du cluster c en calculant la moyenne des pixels appartenant à ce cluster
    }

    double erreurTotale = 0.0; // variable pour stocker l'erreur totale de la segmentation, initialisée à zéro
    for(int i = 0; i < image.rows; i++) // boucle pour calculer l'erreur totale de la segmentation en parcourant tous les pixels de l'image
        for(int j = 0; j < image.cols; j++) // boucle pour parcourir les colonnes de l'image
        {
            int cluster = labels.at<int>(i,j); // accéder à l'indice du cluster auquel appartient le pixel actuel à partir de la matrice labels
            erreurTotale += distanceCarree(image.at<Vec3f>(i,j), centres[static_cast<size_t>(cluster)]); // ajouter la distance au carré entre le pixel actuel et le centre de son cluster à l'erreur totale
        }
    return erreurTotale;
}


///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


// ============================================================



// La fonction Mean-Shift


// ============================================================
float distanceCouleur(const Vec3f& a, const Vec3f& b) {
    Vec3f d = a - b;
    return std::sqrt(d.dot(d)); // distance euclidienne entre les couleurs a et b
}

Vec3f meanShiftPixel(const Mat& lab, int x0, int y0, int hs, float hr, int maxIter, float eps) // hs : rayon spatial, hr : rayon de couleur, maxIter : nombre maximum d'itérations, eps : seuil de convergence
{
    Point2f pos((float)x0, (float)y0); // position initiale du pixel à traiter, convertie en float pour les calculs de moyenne
    Vec3f col = lab.at<Vec3f>(y0, x0); // couleur initiale du pixel à traiter, récupérée à partir de l'image lab

    for (int it = 0; it < maxIter; ++it) {
        int xmin = max(0, (int)pos.x - hs); // calculer les limites de la fenêtre de recherche autour de la position actuelle du pixel, en s'assurant qu'elles restent dans les limites de l'image
        int xmax = min(lab.cols - 1, (int)pos.x + hs); // calculer la limite maximale en x de la fenêtre de recherche, en s'assurant qu'elle ne dépasse pas les limites de l'image
        int ymin = max(0, (int)pos.y - hs); // calculer la limite minimale en y de la fenêtre de recherche, en s'assurant qu'elle ne dépasse pas les limites de l'image
        int ymax = min(lab.rows - 1, (int)pos.y + hs); // calculer la limite maximale en y de la fenêtre de recherche, en s'assurant qu'elle ne dépasse pas les limites de l'image

        Point2f sommePos(0, 0); // variable pour stocker la somme des positions des pixels appartenant à la fenêtre de recherche, initialisée à zéro
        Vec3f   sommeCol(0, 0, 0); // variable pour stocker la somme des couleurs des pixels appartenant à la fenêtre de recherche, initialisée à zéro
        int nb = 0;// variable pour compter le nombre de pixels appartenant à la fenêtre de recherche, initialisée à zéro

        for (int y = ymin; y <= ymax; ++y) // boucle pour parcourir les lignes de la fenêtre de recherche
            for (int x = xmin; x <= xmax; ++x) // boucle pour parcourir les colonnes de la fenêtre de recherche
            {
                Vec3f c = lab.at<Vec3f>(y, x); // accéder à la couleur du pixel à la position (x, y) dans l'image lab et la stocker dans la variable c
                if (distanceCouleur(c, col) <= hr) { // vérifier si la distance de couleur entre le pixel actuel et la couleur centrale est inférieure ou égale au rayon de couleur hr
                    sommePos += Point2f((float)x, (float)y); // ajouter la position du pixel actuel à la somme des positions pour calculer la moyenne plus tard
                    sommeCol += c;// ajouter la couleur du pixel actuel à la somme des couleurs pour calculer la moyenne plus tard
                    nb++; // incrémenter le compteur de pixels appartenant à la fenêtre de recherche
                }
            }

        if (nb == 0) break; // si aucun pixel n'appartient à la fenêtre de recherche, sortir de la boucle pour éviter la division par zéro

        Point2f newPos = sommePos * (1.0f / nb); // calculer la nouvelle position du pixel en divisant la somme des positions par le nombre de pixels appartenant à la fenêtre de recherche
        Vec3f   newCol = sommeCol * (1.0f / nb); // calculer la nouvelle couleur du pixel en divisant la somme des couleurs par le nombre de pixels appartenant à la fenêtre de recherche

        float shiftPos = std::sqrt((newPos.x - pos.x) * (newPos.x - pos.x) +
                                   (newPos.y - pos.y) * (newPos.y - pos.y)); // calculer le déplacement de la position du pixel en utilisant la distance euclidienne entre la nouvelle position et l'ancienne position
        float shiftCol = distanceCouleur(newCol, col); // calculer le déplacement de la couleur du pixel en utilisant la distance de couleur entre la nouvelle couleur et l'ancienne couleur
        pos = newPos; // mettre à jour la position du pixel avec la nouvelle position calculée
        col = newCol; // mettre à jour la couleur du pixel avec la nouvelle couleur calculée
        if (shiftPos < eps && shiftCol < eps) break; // si les déplacements de position et de couleur sont tous les deux inférieurs au seuil de convergence eps, sortir de la boucle car le pixel a convergé vers un mode stable
    }
    return col;
}

Mat meanShiftImage(const Mat& lab, int hs, float hr, int maxIter, float eps)
{
    Mat out(lab.size(), CV_32FC3); // créer une nouvelle image de sortie avec la même taille que l'image lab et de type CV_32FC3 (3 canaux de float)
    for (int y = 0; y < lab.rows; ++y) { // boucle pour parcourir les lignes de l'image lab
        for (int x = 0; x < lab.cols; ++x) // boucle pour parcourir les colonnes de l'image lab
            out.at<Vec3f>(y, x) = meanShiftPixel(lab, x, y, hs, hr, maxIter, eps); // appliquer la fonction meanShiftPixel à chaque pixel de l'image lab et stocker le résultat dans l'image de sortie out
    }
    return out;
}


///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


// ============================================================


// Affichage style subplot Matlab


// ============================================================
void afficherSubplot(const vector<Mat>& images, const vector<string>& labels,
                     const string& nomFenetre, int nbColonnes = 2)
{
    int nbImages     = (int)images.size(); // nombre total d'images à afficher, obtenu à partir de la taille du vecteur images
    int nbLignes     = (nbImages + nbColonnes - 1) / nbColonnes; // calcul du nombre de lignes nécessaires pour afficher toutes les images, en arrondissant vers le haut si nécessaire
    int largeurImg   = images[0].cols;
    int hauteurImg   = images[0].rows;
    int marge        = 20; // marge entre les images et les labels, ainsi qu'entre les images elles-mêmes
    int hauteurLabel = 30; // hauteur réservée pour les labels au-dessus de chaque image

    int largeurFenetre = nbColonnes * largeurImg + (nbColonnes + 1) * marge; // calcul de la largeur totale de la fenêtre d'affichage en fonction du nombre de colonnes, de la largeur des images et des marges
    int hauteurFenetre = nbLignes * (hauteurImg + hauteurLabel) + (nbLignes + 1) * marge; // calcul de la hauteur totale de la fenêtre d'affichage en fonction du nombre de lignes, de la hauteur des images, de la hauteur des labels et des marges

    // Fond gris foncé
    Mat fenetre(hauteurFenetre, largeurFenetre, CV_8UC3, Scalar(50, 50, 50)); // créer une nouvelle image pour la fenêtre d'affichage avec un fond gris foncé (50, 50, 50) et de type CV_8UC3 (3 canaux de uchar)

    for (int idx = 0; idx < (int)images.size(); idx++) // boucle pour parcourir toutes les images à afficher
    {
        size_t i = static_cast<size_t>(idx); // cast une seule fois pour tous les accès

        int col = idx % nbColonnes; // calcul de la colonne dans laquelle afficher l'image actuelle en utilisant l'opérateur modulo avec le nombre de colonnes
        int lig = idx / nbColonnes; // calcul de la ligne dans laquelle afficher l'image actuelle en utilisant la division entière par le nombre de colonnes
        int x = marge + col * (largeurImg + marge); // calcul de la coordonnée x du coin supérieur gauche de l'image actuelle en fonction de la colonne, de la largeur des images et des marges
        int y = marge + hauteurLabel + lig * (hauteurImg + hauteurLabel + marge); //  calcul de la coordonnée y du coin supérieur gauche de l'image actuelle en fonction de la ligne, de la hauteur des images, de la hauteur des labels et des marges

        // Convertir en BGR si nécessaire
        Mat imgBGR;
        if (images[i].channels() == 1)
            cvtColor(images[i], imgBGR, COLOR_GRAY2BGR);
        else
            imgBGR = images[i].clone();

        // Redimensionner si nécessaire
        if (imgBGR.size() != images[0].size())
            resize(imgBGR, imgBGR, images[0].size());

        // Copier l'image dans la fenêtre
        imgBGR.copyTo(fenetre(Rect(x, y, largeurImg, hauteurImg)));

        // Label au dessus de l'image
        putText(fenetre, labels[i],
                Point(x, y - 5),
                FONT_HERSHEY_SIMPLEX, 0.7, Scalar(255, 255, 255), 2);
    }

    imshow(nomFenetre, fenetre);
    waitKey(0);
    destroyWindow(nomFenetre);
}



///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// ============================================================


// Evaluation de la segmentation


// ============================================================
void evaluerSegmentation(const Mat& affiche, const Mat& groundTruth,
                         const string& nomfonction, bool afficherImages = false)
{
    Mat segGray;
    cvtColor(affiche, segGray, COLOR_BGR2GRAY); // convertir l'image de segmentation en niveaux de gris pour faciliter la comparaison avec le ground truth
    threshold(segGray, segGray, 128, 255, THRESH_BINARY); // appliquer un seuillage binaire à l'image de segmentation pour obtenir une image binaire où les pixels appartenant à la segmentation sont blancs (255) et les autres sont noirs (0)

    PRINT_MAT_INFO(segGray);

    if (segGray.empty() || groundTruth.empty()) {
        cout << "Erreur : impossible de charger les images." << endl;
        return;
    }
    if (segGray.size() != groundTruth.size() || segGray.type() != groundTruth.type()) {
        cout << "Erreur : images incompatibles." << endl;
        return;
    }

    if (afficherImages)
        afficherSubplot({segGray, groundTruth},
                        {"Segmentation - " + nomfonction, "Ground Truth"},
                        "Evaluation - " + nomfonction, 2);

    double VP = 0, FP = 0, VN = 0, FN = 0; // variables pour compter les vrais positifs, faux positifs, vrais négatifs et faux négatifs, initialisées à zéro
    for (int i = 0; i < segGray.rows; i++) // boucle pour parcourir les lignes de l'image de segmentation
        for (int j = 0; j < segGray.cols; j++)
        {
            uchar seg_pixel = segGray.at<uchar>(i, j); // accéder au pixel à la ligne i et à la colonne j de l'image de segmentation, et le stocker dans la variable seg_pixel
            uchar gt_pixel  = groundTruth.at<uchar>(i, j); // accéder au pixel à la ligne i et à la colonne j de l'image de ground truth, et le stocker dans la variable gt_pixel
            if      (seg_pixel == 255 && gt_pixel == 255) VP++; // si le pixel de segmentation est blanc (255) et le pixel de ground truth est également blanc (255), cela correspond à un vrai positif, donc incrémenter VP
            else if (seg_pixel == 255 && gt_pixel == 0)   FP++; // si le pixel de segmentation est blanc (255) mais le pixel de ground truth est noir (0), cela correspond à un faux positif, donc incrémenter FP
            else if (seg_pixel == 0   && gt_pixel == 0)   VN++; // si le pixel de segmentation est noir (0) et le pixel de ground truth est également noir (0), cela correspond à un vrai négatif, donc incrémenter VN
            else if (seg_pixel == 0   && gt_pixel == 255) FN++; // si le pixel de segmentation est noir (0) mais le pixel de ground truth est blanc (255), cela correspond à un faux négatif, donc incrémenter FN
        }

    double N         = VP + FP + VN + FN; // nombre total de pixels
    double precision = VP / (VP + FP); // La précision (precision) est le rapport entre les vrais positifs (VP) et la somme des vrais positifs et des faux positifs (VP + FP). Une précision de 1 signifie que tous les pixels identifiés comme appartenant à la segmentation sont effectivement corrects, tandis qu'une précision de 0 signifie que tous les pixels identifiés comme appartenant à la segmentation sont incorrects.
    double recall    = VP / (VP + FN); // Un recall de 1 signifie que tous les pixels pertinents ont été trouvés par la segmentation, tandis qu'un recall de 0 signifie que aucun pixel pertinent n'a été trouvé.
    double f1_score  = (2.0 * VP) / (2.0 * VP + FP + FN); // Le F1-score est une mesure de la performance globale de la segmentation qui combine à la fois la précision et le rappel. Un F1-score de 1 signifie que la segmentation a une précision et un rappel parfaits, tandis qu'un F1-score de 0 signifie que la segmentation a une précision ou un rappel de zéro.

    cout << "\n Évaluation de la segmentation " << nomfonction << ":" << endl;
    cout << " - VP : " << 100.0 * VP / N << " %" << endl;
    cout << " - FP : " << 100.0 * FP / N << " %" << endl;
    cout << " - VN : " << 100.0 * VN / N << " %" << endl;
    cout << " - FN : " << 100.0 * FN / N << " %" << endl;
    cout << " - Précision : " << precision << endl;
    cout << " - Rappel    : " << recall    << endl;
    cout << " - F1-score  : " << f1_score  << endl;
}

// ============================================================ 



                            //MAIN 



//============================================================

int main(int argc, char** argv)
{

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
    // ================== ARGUMENTS  ==================
    const std::string keys =
        "{help h usage ?   |       | print this message                    }"
        "{input i          |<none> | input image file                      }"
        "{k                |2      | number of clusters                    }"
        "{groundtruth gt   |       | ground truth image (optional)         }"
        "{hs               |8      | spatial radius (pixels)               }"
        "{hr               |6.0    | color radius (Lab units)              }"
        "{maxIter          |10     | maximum number of iterations          }"
        "{eps              |0.3    | convergence threshold                 }";

    CommandLineParser parser(argc, argv, keys);
    parser.about("K-means and Mean shift clustering application");

    if (parser.has("help")) { parser.printMessage(); return EXIT_SUCCESS; }

    const string imageFilename       = parser.get<string>("input");
    const int    k                   = parser.get<int>("k");
    const string groundTruthFilename = parser.get<string>("groundtruth");
    const int    hs                  = parser.get<int>("hs");
    const float  hr                  = parser.get<float>("hr");
    const int    maxIter             = parser.get<int>("maxIter");
    const float  eps                 = parser.get<float>("eps");

    if (!parser.check()) { parser.printErrors(); return EXIT_FAILURE; }

    cout << " Program called with the following arguments:" << endl;
    cout << " \timage file: " << imageFilename << endl;
    cout << " \tk: " << k << endl;
    if (!groundTruthFilename.empty())
        cout << " \tground truth: " << groundTruthFilename << endl;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


    // ================== CHARGEMENT IMAGE ==================
    Mat m = imread(imageFilename, IMREAD_COLOR);
    if (m.empty()) {
        cerr << "Error: Impossible d'ouvrir " << imageFilename << endl;
        return EXIT_FAILURE;
    }
    PRINT_MAT_INFO(m);

    Mat groundTruth;
    if (!groundTruthFilename.empty())
        groundTruth = imread(groundTruthFilename, IMREAD_GRAYSCALE);

    Mat mFloat;
    m.convertTo(mFloat, CV_32F);


///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


    // ================== K-MEANS OPENCV ==================
    Mat data = mFloat.reshape(1, mFloat.rows * mFloat.cols);
    Mat labels, centers;

    kmeans(data, k, labels,
           TermCriteria(TermCriteria::EPS + TermCriteria::COUNT, 10, 1.0),
           3, KMEANS_PP_CENTERS, centers); // appliquer l'algorithme de k-means d'OpenCV sur les données de l'image, en utilisant les critères d'arrêt basés sur le nombre d'itérations et la convergence, avec 3 tentatives pour trouver les meilleurs centres initiaux, et en utilisant la méthode KMEANS_PP_CENTERS pour l'initialisation des centres

    Mat segplat(data.rows, 3, CV_32F);
    for (int i = 0; i < data.rows; i++)
        segplat.at<Vec3f>(i) = centers.at<Vec3f>(labels.at<int>(i)); // créer une nouvelle matrice segplat pour stocker les couleurs des pixels segmentés, en assignant à chaque pixel la couleur du centre de son cluster correspondant

    Mat affiche;
    segplat.reshape(3, m.rows).convertTo(affiche, CV_8U);  // remodeler la matrice segplat pour qu'elle ait la même taille que l'image d'origine, et convertir les valeurs de type float en type unsigned char (CV_8U) pour pouvoir les afficher correctement

    // Affichage : Original | K-means OpenCV
    afficherSubplot({m, affiche},
                    {"Original", "K-means OpenCV"},
                    "Original | K-means OpenCV", 2); // afficher les images d'origine et de segmentation côte à côte dans une fenêtre d'affichage, avec les labels "Original" et "K-means OpenCV", et un titre "Original | K-means OpenCV"

    
                    
    // ================== Evaluation K-means OpenCV ==================
    if (!groundTruth.empty())
        evaluerSegmentation(affiche, groundTruth, "K-means OpenCV", true); // évaluer la qualité de la segmentation obtenue par le k-means d'OpenCV en comparant l'image de segmentation avec le ground truth, et afficher les résultats d'évaluation dans une fenêtre d'affichage avec les images correspondantes


///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
    
    // ================== MÉTHODE DU COUDE ==================
    cout << "\n===== Méthode du coude =====" << endl;
    for(int kTest = 1; kTest <= 20; kTest++)
    {
        Mat labelsTemp; vector<Vec3f> centresTemp;
        double erreur = kmeansManuel(mFloat, kTest, labelsTemp, centresTemp);
        cout << "k = " << kTest << "  -> Erreur = " << erreur << endl;
    }

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

    // ================== K-MEANS MANUEL ==================
    Mat labelsFinal; vector<Vec3f> centresFinaux;
    kmeansManuel(mFloat, k, labelsFinal, centresFinaux);

    Mat segmentation(m.size(), CV_32FC3);
    for(int i = 0; i < m.rows; i++)
        for(int j = 0; j < m.cols; j++)
            segmentation.at<Vec3f>(i,j) = centresFinaux[static_cast<size_t>(labelsFinal.at<int>(i,j))];

    Mat affiche1;
    segmentation.convertTo(affiche1, CV_8U);

    // =========== Affichage : K-means OpenCV | K-means Manuel ================
    afficherSubplot({affiche, affiche1},
                    {"K-means OpenCV", "K-means Manuel"},
                    "K-means OpenCV | K-means Manuel", 2);

    // ========= Evaluation K-means Manuel ==================
    if (!groundTruth.empty())
        evaluerSegmentation(affiche1, groundTruth, "K-means Manuel", true);

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


    // ================== MEAN-SHIFT ==================
    Mat lab;
    m.convertTo(lab, CV_32FC3);

    Mat filteredLab = meanShiftImage(lab, hs, hr, maxIter, eps); // appliquer la fonction meanShiftImage à l'image lab pour obtenir une image filtrée par la méthode de mean-shift, en utilisant les paramètres spécifiés pour le rayon spatial, le rayon de couleur, le nombre maximum d'itérations et le seuil de convergence

    Mat filteredBgr;
    filteredLab.convertTo(filteredBgr, CV_8UC3); // convertir l'image filtrée de type CV_32FC3 en type CV_8UC3 pour pouvoir l'afficher correctement
    imwrite("meanshift_filtre.png", filteredBgr); 

    // ==== Affichage : Original | Mean-Shift ================
    afficherSubplot({m, filteredBgr},
                    {"Original", "Mean-Shift"},
                    "Original | Mean-Shift", 2);

    
    // ======   Evaluation Mean-Shift ================
    if (!groundTruth.empty())
        evaluerSegmentation(filteredBgr, groundTruth, "Mean-Shift", true); // évaluer la qualité de la segmentation obtenue par la méthode de mean-shift en comparant l'image filtrée avec le ground truth, et afficher les résultats d'évaluation dans une fenêtre d'affichage avec les images correspondantes

    
    
 ///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////   
    
    // ================== BILAN FINAL : grille 2x2 ==================
    afficherSubplot({m, affiche, affiche1, filteredBgr},
                    {"Original", "K-means OpenCV", "K-means Manuel", "Mean-Shift"},
                    "Comparaison finale", 2);

    return EXIT_SUCCESS;
}