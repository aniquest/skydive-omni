package studio.dive;

import java.text.Normalizer;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;

/** Exact accessibility names for symbols that buttons display visually. */
final class KeyLabels {
    private static final Map<String,String> names=new HashMap<>();
    static {
        alias("×","*","乘","乘以","乘号","multiply","multiply by","times","multiplication");
        alias("÷","/","除","除以","除号","divide","divide by","division");
        alias("+","加","加号","加上","plus","add","addition");
        alias("-","−","减","减号","减去","minus","subtract","subtraction");
        alias("=","等于","等号","equals","equal","equal to");
        alias("%","百分号","百分比","percent","percentage","percent sign");
        alias(".","小数点","decimal","decimal point","point");
        alias("ac","清除","全部清除","清空","clear","all clear","clear all");
        alias("(","左括号","左圆括号","left parenthesis","open parenthesis");
        alias(")","右括号","右圆括号","right parenthesis","close parenthesis");
    }
    private static void alias(String symbol,String... labels){
        for(String label:labels)names.put(label,symbol);
    }
    private static String normalized(String value){
        String key=Normalizer.normalize(value,Normalizer.Form.NFKC).toLowerCase(Locale.ROOT);
        return names.getOrDefault(key,key);
    }
    static int rank(String key,String label){
        if(key.isEmpty()||label.isEmpty())return 0;
        if(key.equals(label))return 3;
        if(key.equalsIgnoreCase(label))return 2;
        return normalized(key).equals(normalized(label))?1:0;
    }
}
