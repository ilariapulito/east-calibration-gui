# Flowchart del protocollo di calibrazione

Il diagramma descrive il flusso implementato nella GUI. La calibrazione di
lettura è facoltativa: può assegnare automaticamente i canali ECR/FCR oppure
l'operatore può inserirli manualmente nella pagina di stimolazione.

```mermaid
flowchart TD
    A([Inizio]) --> B{Hardware EAST connesso?}
    B -- No --> B1[Connettere la porta COM]
    B1 --> B
    B -- Sì --> C{Come selezionare i canali ECR/FCR?}

    subgraph READ[1. Calibrazione di lettura EMG]
        C -- Automaticamente --> D[Inserire la sequenza di movimenti<br/>0 = flessione/FCR, 1 = estensione/ECR]
        D --> E[Avviare campionamento<br/>e registrare 16 canali EMG]
        E --> F[Terminare il campionamento]
        F --> G{Sequenza valida<br/>e dati disponibili?}
        G -- No --> G1[Mostrare errore]
        G1 --> D
        G -- Sì --> H[Filtrare EMG 20-450 Hz<br/>e calcolare inviluppo RMS]
        H --> I[Rilevare le attivazioni<br/>e confrontare il numero con la sequenza]
        I --> J{Numero di attivazioni<br/>corrispondente?}
        J -- No --> J1[Azzerare i canali selezionati<br/>e ripetere la registrazione]
        J1 --> D
        J -- Sì --> K[Classificare le attivazioni per tipo<br/>e selezionare i canali ECR e FCR migliori]
    end

    C -- Manualmente --> L[Inserire i canali ECR e FCR<br/>nella pagina di stimolazione]
    K --> M[Usare i canali ECR/FCR selezionati]
    L --> M

    subgraph STIM[2. Calibrazione di stimolazione]
        M --> N[Selezionare i canali di stimolazione collegati<br/>e impostare giri, corrente, ISI e pulse width]
        N --> O{Parametri ammessi<br/>e canali ECR/FCR distinti?}
        O -- No --> O1[Correggere i parametri]
        O1 --> N
        O -- Sì --> P[Iniziare ricerca Mediana/FCR<br/>solo sui canali selezionati]
        P --> P1[Avviare acquisizione EMG<br/>e attendere 3 s senza stimolazione]
        P1 --> Q[Applicare gli impulsi al livello di corrente<br/>e acquisire i 16 canali EMG]
        Q --> R[Terminare il round e analizzare<br/>le risposte evocate]
        R --> S{Risposta valida<br/>sul canale FCR o vicino?}
        S -- Sì --> T[Memorizzare elettrodo Mediano/FCR]
        S -- No --> U{Ci sono altri round<br/>entro il limite di corrente?}
        U -- Sì --> V[Aumentare la corrente]
        V --> Q
        U -- No --> W[Mediano non trovato<br/>eventuale rotazione del bracciale]
    end

    T --> AF[Salvare round e risultati<br/>concludere la calibrazione]
    W --> AF
    AF --> AG([Fine])
    Q -. Interruzione manuale .-> AH[Arrestare la stimolazione<br/>e salvare il round acquisito]
    AH --> AG
```

### Note operative

- La calibrazione di lettura è facoltativa. Senza di essa, inserire manualmente
  due canali distinti (1-16) per ECR e FCR nella pagina di stimolazione.
- Se si esegue la calibrazione di lettura, la sequenza deve contenere solo `0`
  e `1`; il numero di burst rilevati deve coincidere con il numero di elementi
  della sequenza.
- I canali ECR e FCR vengono scelti in base all'energia di attivazione; se
  coincidono, viene selezionato un canale FCR alternativo.
- La calibrazione di stimolazione cerca solo il nervo mediano, usando il canale
  FCR e i canali di stimolazione selezionati (1-8). È possibile lasciare
  deselezionati i canali non collegati, anche se si trovano tra canali attivi.
  Solo i canali selezionati ricevono corrente; gli altri restano a zero.
  Il canale ECR resta visibile e viene escluso dalla ricerca sui canali vicini.
- La ricerca di stimolazione valuta le risposte sul canale principale prima
  di ricorrere ai canali vicini. Ogni round viene salvato.
- Ogni round inizia con 3 secondi senza stimolazione (`timeOFF=3`), poi attiva
  la finestra ON. La durata ON è calcolata dall'ultimo impulso previsto
  (canali selezionati, giri e ISI), con un secondo aggiuntivo per fermarsi prima
  del successivo intervallo.
- Corrente, incremento, numero massimo di round, ISI e pulse width sono
  configurabili; l'ISI deve essere espresso in secondi interi e la corrente
  non può superare il limite del dispositivo (20 mA).
- Durante i round di stimolazione, la persona deve rimanere ferma. Il pulsante
  di arresto interrompe la procedura.
