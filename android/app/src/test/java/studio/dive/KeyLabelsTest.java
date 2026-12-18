package studio.dive;

/** Host JVM test. No Android device, network, or model is required. */
public final class KeyLabelsTest {
    public static void main(String[] args){
        String[][] pairs={
            {"×","乘","times"},{"÷","除","divide"},{"+","加","plus"},
            {"-","减","minus"},{"=","等于","equals"},{"%","百分号","percent"},
            {".","小数点","decimal point"},{"AC","清除","clear all"},
            {"(","左括号","open parenthesis"},{")","右括号","close parenthesis"}
        };
        for(String[] row:pairs){
            for(String alias:row){
                if(KeyLabels.rank(row[0],alias)<=0||KeyLabels.rank(alias,row[0])<=0)
                    throw new AssertionError("Missing alias for "+row[0]);
            }
            if(KeyLabels.rank(row[0],row[0])<=KeyLabels.rank(row[0],row[1]))
                throw new AssertionError("Exact match must win");
        }
        for(String[] pair:new String[][]{
                {"1","12"},{"2","已选择 2"},{"clear","clear history"},{"×","x"},
                {"+","-"},{"=","equals 3"},{"",""},{"AC","C"},{"打开","打开@"}}){
            if(KeyLabels.rank(pair[0],pair[1])!=0)throw new AssertionError("Unexpected match");
        }
    }
}
