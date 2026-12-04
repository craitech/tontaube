"""Texts of the 5090 speed bench and serving checks (no digits, so the verbalizer does not matter)."""

SHORT_EN = "Welcome to Tontaube. This is a short test of the streaming model."
MEDIUM_EN = ("The old lighthouse at the edge of the bay had stood for almost two hundred years, and every evening the "
             "keeper climbed the narrow stairs to light the lamp. Ships far out at sea still steered by that small, "
             "steady flame. Nobody in town could remember a night without it.")
LONG_EN = ("The quick brown fox jumps over the lazy dog while the sun sets behind the hills. After a long day of "
           "walking, the travellers finally reached the small village by the river. They were greeted by the "
           "innkeeper, who offered them warm soup and a place to rest for the night. In the morning, the whole "
           "valley lay under a thin layer of mist, and the church bells rang slowly across the fields. A farmer "
           "drove his cart down the muddy road, whistling an old tune that nobody remembered the name of. The "
           "travellers packed their bags, thanked the innkeeper for his kindness, and set off toward the mountains, "
           "where the road grew steep and the air turned cold. By noon they had crossed the first ridge, and from "
           "there they could see the distant lake shining like a piece of polished silver in the afternoon light. The next day the weather turned, and they sheltered in a stone hut until the rain had passed.")
MEDIUM_DE = ("Der alte Leuchtturm am Rand der Bucht stand seit fast zweihundert Jahren, und jeden Abend stieg der "
             "Wärter die schmale Treppe hinauf, um die Lampe anzuzünden. Schiffe weit draußen auf dem Meer richteten "
             "sich noch immer nach dieser kleinen, ruhigen Flamme.")

# serving check (a): one sentence and one ~900-character multi-segment paragraph per language
CHECK = {
    "english": (SHORT_EN, LONG_EN),
    "german": (
        "Willkommen bei Tontaube. Dies ist ein kurzer Test des Streaming-Modells.",
        "Nach einem langen Tag auf den Beinen erreichten die Wanderer endlich das kleine Dorf am Fluss. Der Wirt "
        "begrüßte sie freundlich, bot ihnen eine warme Suppe an und zeigte ihnen ein Zimmer, in dem sie die Nacht "
        "verbringen konnten. Am nächsten Morgen lag das ganze Tal unter einer dünnen Nebelschicht, und die "
        "Kirchenglocken läuteten langsam über die Felder. Ein Bauer fuhr mit seinem Karren die schlammige Straße "
        "entlang und pfiff eine alte Melodie, deren Namen niemand mehr kannte. Die Wanderer packten ihre Taschen, "
        "bedankten sich beim Wirt für seine Gastfreundschaft und machten sich auf den Weg in die Berge, wo der Pfad "
        "steil wurde und die Luft kalt. Gegen Mittag hatten sie den ersten Bergrücken überquert, und von dort aus "
        "sahen sie in der Ferne den See, der im Licht des Nachmittags wie ein Stück poliertes Silber glänzte. Am folgenden Tag schlug das Wetter um, und sie suchten Schutz in einer Steinhütte, bis der Regen vorüber war."),
    "spanish": (
        "Bienvenidos a Tontaube. Esta es una breve prueba del modelo de transmisión.",
        "Después de un largo día de camino, los viajeros por fin llegaron al pequeño pueblo junto al río. El posadero "
        "los recibió con amabilidad, les ofreció una sopa caliente y un lugar donde descansar durante la noche. Por "
        "la mañana, todo el valle estaba cubierto por una fina capa de niebla, y las campanas de la iglesia sonaban "
        "lentamente sobre los campos. Un granjero conducía su carreta por el camino embarrado, silbando una melodía "
        "antigua cuyo nombre nadie recordaba. Los viajeros recogieron sus bolsas, dieron las gracias al posadero por "
        "su hospitalidad y se pusieron en marcha hacia las montañas, donde el camino se volvía empinado y el aire "
        "frío. Al mediodía habían cruzado la primera cresta, y desde allí podían ver a lo lejos el lago, que "
        "brillaba como un trozo de plata pulida bajo la luz de la tarde. Al día siguiente cambió el tiempo, y se refugiaron en una cabaña de piedra hasta que pasó la lluvia."),
    "french": (
        "Bienvenue chez Tontaube. Ceci est un court essai du modèle de diffusion en continu.",
        "Après une longue journée de marche, les voyageurs arrivèrent enfin au petit village au bord de la rivière. "
        "L'aubergiste les accueillit chaleureusement, leur offrit une soupe chaude et un endroit où se reposer pour "
        "la nuit. Le lendemain matin, toute la vallée était couverte d'une fine couche de brume, et les cloches de "
        "l'église sonnaient lentement au-dessus des champs. Un fermier conduisait sa charrette sur le chemin boueux "
        "en sifflant un vieil air dont personne ne se rappelait le nom. Les voyageurs rangèrent leurs sacs, "
        "remercièrent l'aubergiste de sa gentillesse et se mirent en route vers les montagnes, où le chemin devenait "
        "raide et l'air froid. À midi, ils avaient franchi la première crête, et de là ils apercevaient au loin le "
        "lac, qui brillait comme un morceau d'argent poli dans la lumière de l'après-midi. Le jour suivant, le temps changea, et ils s'abritèrent dans une cabane de pierre jusqu'à la fin de la pluie."),
    "dutch": (
        "Welkom bij Tontaube. Dit is een korte test van het streamingmodel.",
        "Na een lange dag lopen bereikten de reizigers eindelijk het kleine dorp aan de rivier. De herbergier "
        "ontving hen vriendelijk, bood hun een kom warme soep aan en een plek om de nacht door te brengen. De "
        "volgende ochtend lag de hele vallei onder een dunne laag mist, en de kerkklokken luidden langzaam over de "
        "velden. Een boer reed met zijn kar over de modderige weg en floot een oud deuntje waarvan niemand de naam "
        "nog wist. De reizigers pakten hun tassen, bedankten de herbergier voor zijn gastvrijheid en vertrokken "
        "richting de bergen, waar het pad steil werd en de lucht koud. Tegen de middag hadden ze de eerste bergkam "
        "bereikt, en vandaar zagen ze in de verte het meer, dat in het licht van de middag glansde als een stuk "
        "gepoetst zilver. De volgende dag sloeg het weer om, en ze schuilden in een stenen hut tot de regen voorbij was. Daarna zetten ze hun tocht langzaam voort."),
    "portuguese": (
        "Bem-vindos à Tontaube. Este é um breve teste do modelo de transmissão contínua.",
        "Depois de um longo dia de caminhada, os viajantes chegaram finalmente à pequena aldeia junto ao rio. O "
        "estalajadeiro recebeu-os com simpatia, ofereceu-lhes uma sopa quente e um lugar onde descansar durante a "
        "noite. Na manhã seguinte, todo o vale estava coberto por uma fina camada de nevoeiro, e os sinos da igreja "
        "tocavam devagar sobre os campos. Um agricultor conduzia a sua carroça pelo caminho lamacento, assobiando "
        "uma melodia antiga cujo nome ninguém recordava. Os viajantes arrumaram as malas, agradeceram ao "
        "estalajadeiro a hospitalidade e partiram em direção às montanhas, onde o caminho se tornava íngreme e o "
        "ar frio. Ao meio-dia tinham atravessado o primeiro cume, e dali avistavam ao longe o lago, que brilhava "
        "como um pedaço de prata polida na luz da tarde. No dia seguinte o tempo mudou, e abrigaram-se numa cabana de pedra até a chuva passar. Depois continuaram a viagem devagar."),
    "italian": (
        "Benvenuti a Tontaube. Questa è una breve prova del modello di trasmissione continua.",
        "Dopo una lunga giornata di cammino, i viaggiatori raggiunsero finalmente il piccolo villaggio in riva al "
        "fiume. L'oste li accolse con gentilezza, offrì loro una zuppa calda e un posto dove riposare per la notte. "
        "La mattina seguente l'intera valle era coperta da un sottile strato di nebbia, e le campane della chiesa "
        "suonavano lentamente sui campi. Un contadino guidava il suo carro lungo la strada fangosa, fischiettando "
        "una vecchia melodia di cui nessuno ricordava il nome. I viaggiatori prepararono le borse, ringraziarono "
        "l'oste per la sua ospitalità e si incamminarono verso le montagne, dove il sentiero diventava ripido e "
        "l'aria fredda. A mezzogiorno avevano superato la prima cresta, e da lassù vedevano in lontananza il lago, "
        "che brillava come un pezzo di argento lucido nella luce del pomeriggio. Il giorno dopo il tempo cambiò, e si rifugiarono in una capanna di pietra finché la pioggia non passò."),
}
